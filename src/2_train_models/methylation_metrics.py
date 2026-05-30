"""Validation metrics for methylation models."""

import numpy as np
import torch
import torch.nn.functional as F

from losses import methylation_binomial_loss


def binomial_nll(logits, y_true, mask):
    """Scalar binomial NLL (same as training loss)."""
    return methylation_binomial_loss(logits, y_true, mask).item()


def _safe_corr(x, y, method="pearson"):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    if method == "pearson":
        return float(np.corrcoef(x, y)[0, 1])
    from scipy.stats import spearmanr

    return float(spearmanr(x, y).correlation)


def compute_prediction_metrics(pred, target, weights=None):
    """
  Compute held-out accuracy-style metrics at masked CpG positions.

  pred, target: 1d arrays of predicted probability and observed fraction (k/n).
  weights: optional per-position coverage (n); used for weighted correlations/MSE.
           When present, count correlations compare pred * n against k.
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.size == 0:
        return {
            "n_positions": 0,
            "binomial_nll": float("nan"),
            "pearson_r": float("nan"),
            "spearman_r": float("nan"),
            "mse": float("nan"),
            "mae": float("nan"),
            "brier": float("nan"),
            "accuracy_at_0.5": float("nan"),
            "count_pearson_r": float("nan"),
            "count_spearman_r": float("nan"),
        }

    pred = np.clip(pred, 1e-6, 1.0 - 1e-6)
    target = np.clip(target, 0.0, 1.0)
    err = pred - target

    metrics = {
        "n_positions": int(pred.size),
        "binomial_nll": float(
            -(target * np.log(pred) + (1.0 - target) * np.log(1.0 - pred)).mean()
        ),
        "pearson_r": _safe_corr(pred, target, method="pearson"),
        "spearman_r": _safe_corr(pred, target, method="spearman"),
        "mse": float(np.mean(err**2)),
        "mae": float(np.mean(np.abs(err))),
        "brier": float(np.mean(err**2)),
        "accuracy_at_0.5": float(
            np.mean((pred >= 0.5) == (target >= 0.5))
        ),
    }

    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        w = np.maximum(w, 0.0)
        if w.sum() > 0:
            w_norm = w / w.sum()
            metrics["coverage_weighted_mse"] = float(np.sum(w_norm * err**2))
            metrics["coverage_weighted_mae"] = float(np.sum(w_norm * np.abs(err)))
            # Weighted Pearson via centered values
            mx = np.sum(w_norm * pred)
            my = np.sum(w_norm * target)
            dx = pred - mx
            dy = target - my
            denom = np.sqrt(np.sum(w_norm * dx**2) * np.sum(w_norm * dy**2))
            metrics["coverage_weighted_pearson_r"] = (
                float(np.sum(w_norm * dx * dy) / denom) if denom > 0 else float("nan")
            )
            pred_count = pred * w
            target_count = target * w
            metrics["count_pearson_r"] = _safe_corr(
                pred_count, target_count, method="pearson"
            )
            metrics["count_spearman_r"] = _safe_corr(
                pred_count, target_count, method="spearman"
            )
    return metrics


def format_metrics_tsv_row(chrom, metrics):
    """Single TSV row for held-out prediction metrics."""
    cols = [
        "chrom",
        "n_positions",
        "heldout_binomial_nll",
        "pearson_r",
        "spearman_r",
        "mse",
        "mae",
        "brier",
        "accuracy_at_0.5",
        "count_pearson_r",
        "count_spearman_r",
        "coverage_weighted_pearson_r",
        "coverage_weighted_mse",
        "coverage_weighted_mae",
    ]
    values = {
        "chrom": chrom,
        "n_positions": metrics.get("n_positions", 0),
        "heldout_binomial_nll": metrics.get("binomial_nll", float("nan")),
        "pearson_r": metrics.get("pearson_r", float("nan")),
        "spearman_r": metrics.get("spearman_r", float("nan")),
        "mse": metrics.get("mse", float("nan")),
        "mae": metrics.get("mae", float("nan")),
        "brier": metrics.get("brier", float("nan")),
        "accuracy_at_0.5": metrics.get("accuracy_at_0.5", float("nan")),
        "count_pearson_r": metrics.get("count_pearson_r", float("nan")),
        "count_spearman_r": metrics.get("count_spearman_r", float("nan")),
        "coverage_weighted_pearson_r": metrics.get(
            "coverage_weighted_pearson_r", float("nan")
        ),
        "coverage_weighted_mse": metrics.get("coverage_weighted_mse", float("nan")),
        "coverage_weighted_mae": metrics.get("coverage_weighted_mae", float("nan")),
    }
    header = "\t".join(cols)
    row = "\t".join(
        str(values[c]) if c == "chrom" or c == "n_positions" else f"{values[c]:.8f}"
        for c in cols
    )
    return header, row


@torch.no_grad()
def evaluate_loader(model, loader, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    mask_frac_sum = 0.0
    for seq, y_true, mask in loader:
        seq = seq.to(device)
        y_true = y_true.to(device)
        mask = mask.to(device)
        logits = model(seq)
        total_loss += binomial_nll(logits, y_true, mask)
        n_batches += 1
        mask_frac_sum += mask.float().mean().item()
    if n_batches == 0:
        return float("nan"), 0.0
    return total_loss / n_batches, mask_frac_sum / n_batches
