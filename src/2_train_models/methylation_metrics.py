"""Validation metrics for methylation models."""

import gzip
import numpy as np
import torch
import torch.nn.functional as F

from losses import methylation_binomial_loss

CONTEXT_NAMES = ("island", "shore", "shelf", "open_sea")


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
            "mean_meth_baseline_nll": float("nan"),
            "pearson_r": float("nan"),
            "spearman_r": float("nan"),
            "spearman_r_low": float("nan"),
            "spearman_r_mid": float("nan"),
            "spearman_r_high": float("nan"),
            "mse": float("nan"),
            "mae": float("nan"),
            "brier": float("nan"),
            "accuracy_at_0.5": float("nan"),
            "count_pearson_r": float("nan"),
            "count_spearman_r": float("nan"),
            "ece": float("nan"),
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
        "spearman_r_low":  _safe_corr(pred[target < 0.3],                          target[target < 0.3],                          method="spearman") if (target < 0.3).sum() > 10 else float("nan"),
        "spearman_r_mid":  _safe_corr(pred[(target >= 0.3) & (target < 0.7)],      target[(target >= 0.3) & (target < 0.7)],      method="spearman") if ((target >= 0.3) & (target < 0.7)).sum() > 10 else float("nan"),
        "spearman_r_high": _safe_corr(pred[target >= 0.7],                         target[target >= 0.7],                         method="spearman") if (target >= 0.7).sum() > 10 else float("nan"),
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

    # Baseline NLL: NLL of always predicting the (coverage-weighted) mean methylation
    if weights is not None:
        _w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
        _ws = _w.sum()
        _mean_meth = float(np.sum(_w / _ws * target)) if _ws > 0 else float(np.mean(target))
    else:
        _mean_meth = float(np.mean(target))
    _mean_meth = float(np.clip(_mean_meth, 1e-6, 1.0 - 1e-6))
    metrics["mean_meth_baseline_nll"] = float(
        -(target * np.log(_mean_meth) + (1.0 - target) * np.log(1.0 - _mean_meth)).mean()
    )

    # ECE: expected calibration error across 10 equal-width probability bins
    _bin_edges = np.linspace(0.0, 1.0, 11)
    _ece = 0.0
    for _i in range(10):
        _lo, _hi = _bin_edges[_i], _bin_edges[_i + 1]
        _bm = (pred >= _lo) & (pred <= _hi if _i == 9 else pred < _hi)
        if _bm.sum() == 0:
            continue
        _ece += _bm.sum() / pred.size * abs(pred[_bm].mean() - target[_bm].mean())
    metrics["ece"] = float(_ece)

    return metrics


def format_metrics_tsv_row(chrom, metrics):
    """Single TSV row for held-out prediction metrics."""
    cols = [
        "chrom",
        "n_positions",
        "heldout_binomial_nll",
        "mean_meth_baseline_nll",
        "pearson_r",
        "spearman_r",
        "spearman_r_low",
        "spearman_r_mid",
        "spearman_r_high",
        "mse",
        "mae",
        "brier",
        "accuracy_at_0.5",
        "count_pearson_r",
        "count_spearman_r",
        "coverage_weighted_pearson_r",
        "coverage_weighted_mse",
        "coverage_weighted_mae",
        "ece",
    ]
    values = {
        "chrom": chrom,
        "n_positions": metrics.get("n_positions", 0),
        "heldout_binomial_nll": metrics.get("binomial_nll", float("nan")),
        "mean_meth_baseline_nll": metrics.get("mean_meth_baseline_nll", float("nan")),
        "pearson_r": metrics.get("pearson_r", float("nan")),
        "spearman_r": metrics.get("spearman_r", float("nan")),
        "spearman_r_low": metrics.get("spearman_r_low", float("nan")),
        "spearman_r_mid": metrics.get("spearman_r_mid", float("nan")),
        "spearman_r_high": metrics.get("spearman_r_high", float("nan")),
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
        "ece": metrics.get("ece", float("nan")),
    }
    header = "\t".join(cols)
    row = "\t".join(
        str(values[c]) if c == "chrom" or c == "n_positions" else f"{values[c]:.8f}"
        for c in cols
    )
    return header, row


def load_cpg_islands(cpg_island_bed, chrom):
    """Load CpG island intervals for one chromosome from a BED file (plain or gzipped)."""
    opener = gzip.open if cpg_island_bed.endswith(".gz") else open
    records = []
    with opener(cpg_island_bed, "rt") as fh:
        for line in fh:
            if line.startswith(("#", "track", "browser")):
                continue
            parts = line.split()
            if len(parts) >= 3 and parts[0] == chrom:
                records.append((int(parts[1]), int(parts[2])))
    if not records:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    records.sort()
    starts = np.array([r[0] for r in records], dtype=np.int64)
    ends = np.array([r[1] for r in records], dtype=np.int64)
    return starts, ends


def _positions_in_intervals(positions, starts, ends):
    """Boolean mask: True where each position falls in any [start, end) interval."""
    if len(starts) == 0:
        return np.zeros(len(positions), dtype=bool)
    idx = np.searchsorted(starts, positions, side="right") - 1
    safe = np.clip(idx, 0, len(starts) - 1)
    return (idx >= 0) & (ends[safe] > positions)


def assign_cpg_contexts_from_beds(positions, context_intervals):
    """Assign context labels from pre-annotated per-context interval dicts.

    context_intervals: dict mapping context name -> (starts, ends) sorted int64 arrays,
    loaded from separate cpg_islands.bed / cpg_shores.bed / cpg_shelves.bed / cpg_opensea.bed.
    Priority order: island > shore > shelf > open_sea.
    Positions absent from all intervals default to "open_sea".
    """
    positions = np.asarray(positions, dtype=np.int64)
    contexts = np.full(len(positions), "open_sea", dtype=object)
    for ctx in ("open_sea", "shelf", "shore", "island"):
        if ctx not in context_intervals:
            continue
        starts, ends = context_intervals[ctx]
        contexts[_positions_in_intervals(positions, starts, ends)] = ctx
    return contexts


def assign_cpg_contexts(positions, island_starts, island_ends, shore_dist=2000, shelf_dist=4000):
    """Return context label ("island"/"shore"/"shelf"/"open_sea") for each position.

    shore: within shore_dist bp of a CpG island boundary.
    shelf: within shelf_dist bp but beyond shore_dist.
    """
    positions = np.asarray(positions, dtype=np.int64)
    contexts = np.full(len(positions), "open_sea", dtype=object)
    if len(positions) == 0 or len(island_starts) == 0:
        return contexts

    # Rightmost island with start <= position
    idx = np.searchsorted(island_starts, positions, side="right") - 1
    safe = np.clip(idx, 0, len(island_starts) - 1)
    in_island = (idx >= 0) & (island_ends[safe] > positions)
    contexts[in_island] = "island"

    rem = ~in_island
    if not rem.any():
        return contexts

    pos_r = positions[rem]
    idx_r = idx[rem]

    safe_up = np.clip(idx_r, 0, len(island_ends) - 1)
    dist_up = np.where(idx_r >= 0, (pos_r - island_ends[safe_up]).astype(float), np.inf)

    idx_dn = idx_r + 1
    safe_dn = np.clip(idx_dn, 0, len(island_starts) - 1)
    dist_dn = np.where(
        idx_dn < len(island_starts),
        (island_starts[safe_dn] - pos_r).astype(float),
        np.inf,
    )

    min_dist = np.minimum(dist_up, dist_dn)
    ctx_r = np.full(len(pos_r), "open_sea", dtype=object)
    ctx_r[min_dist <= shore_dist] = "shore"
    ctx_r[(min_dist > shore_dist) & (min_dist <= shelf_dist)] = "shelf"
    contexts[rem] = ctx_r
    return contexts


def compute_per_context_metrics(pred, target, contexts, weights=None):
    """Compute prediction metrics stratified by CpG context."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    results = {}
    for ctx in CONTEXT_NAMES:
        mask = contexts == ctx
        w = weights[mask] if (weights is not None and mask.any()) else None
        results[ctx] = compute_prediction_metrics(pred[mask], target[mask], weights=w)
    return results


def format_per_context_metrics_tsv(chrom, per_context):
    """TSV with one row per CpG context, all columns from format_metrics_tsv_row plus context."""
    cols = [
        "chrom", "context", "n_positions",
        "binomial_nll", "mean_meth_baseline_nll",
        "pearson_r", "spearman_r",
        "spearman_r_low", "spearman_r_mid", "spearman_r_high",
        "mse", "mae", "brier", "accuracy_at_0.5",
        "count_pearson_r", "count_spearman_r",
        "coverage_weighted_pearson_r", "coverage_weighted_mse", "coverage_weighted_mae",
        "ece",
    ]
    header = "\t".join(cols)

    def _fmt(v):
        try:
            fv = float(v)
            return f"{fv:.8f}" if np.isfinite(fv) else "nan"
        except (TypeError, ValueError):
            return "nan"

    rows = []
    for ctx in CONTEXT_NAMES:
        m = per_context.get(ctx, {})
        row = "\t".join([
            chrom, ctx, str(m.get("n_positions", 0)),
            _fmt(m.get("binomial_nll")), _fmt(m.get("mean_meth_baseline_nll")),
            _fmt(m.get("pearson_r")), _fmt(m.get("spearman_r")),
            _fmt(m.get("spearman_r_low")), _fmt(m.get("spearman_r_mid")), _fmt(m.get("spearman_r_high")),
            _fmt(m.get("mse")), _fmt(m.get("mae")),
            _fmt(m.get("brier")), _fmt(m.get("accuracy_at_0.5")),
            _fmt(m.get("count_pearson_r")), _fmt(m.get("count_spearman_r")),
            _fmt(m.get("coverage_weighted_pearson_r")),
            _fmt(m.get("coverage_weighted_mse")),
            _fmt(m.get("coverage_weighted_mae")),
            _fmt(m.get("ece")),
        ])
        rows.append(row)
    return header, rows


_COVERAGE_BINS = [(1, 5), (5, 10), (10, 20), (20, 50), (50, None)]


def compute_calibration_bins(pred, target, n_bins=10):
    """Reliability diagram data: mean predicted prob vs mean observed fraction per bin.

    Binned by predicted probability. Used to spot systematic over/under-confidence.
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (pred >= lo) & (pred <= hi if i == n_bins - 1 else pred < hi)
        n = int(mask.sum())
        rows.append({
            "bin_lo": float(lo),
            "bin_hi": float(hi),
            "bin_center": float((lo + hi) / 2),
            "n_positions": n,
            "mean_pred": float(pred[mask].mean()) if n > 0 else float("nan"),
            "mean_obs":  float(target[mask].mean()) if n > 0 else float("nan"),
        })
    return rows


def compute_coverage_calibration(pred, target, weights):
    """Calibration statistics stratified by coverage depth.

    Miscalibration at low coverage is expected (noisy signal).
    Miscalibration at high coverage indicates a model problem.
    """
    pred    = np.asarray(pred,    dtype=np.float64)
    target  = np.asarray(target,  dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    rows = []
    for lo, hi in _COVERAGE_BINS:
        mask = (weights >= lo) & (weights < hi) if hi is not None else (weights >= lo)
        label = f"{lo}-{hi}" if hi is not None else f">={lo}"
        n = int(mask.sum())
        if n == 0:
            rows.append({"coverage_bin": label, "n_positions": 0,
                         "mean_pred": float("nan"), "mean_obs": float("nan"),
                         "mae": float("nan"), "pearson_r": float("nan")})
            continue
        p, t = pred[mask], target[mask]
        rows.append({
            "coverage_bin": label,
            "n_positions": n,
            "mean_pred": float(p.mean()),
            "mean_obs":  float(t.mean()),
            "mae":       float(np.abs(p - t).mean()),
            "pearson_r": _safe_corr(p, t, method="pearson"),
        })
    return rows


def _fmt_calibration_row(row, float_keys):
    parts = []
    for k, v in row.items():
        if k in float_keys:
            parts.append("nan" if not np.isfinite(float(v)) else f"{float(v):.8f}")
        else:
            parts.append(str(v))
    return "\t".join(parts)


def format_calibration_bins_tsv(chrom, rows):
    """TSV for reliability diagram data."""
    cols = ["chrom", "bin_lo", "bin_hi", "bin_center", "n_positions", "mean_pred", "mean_obs"]
    float_keys = {"bin_lo", "bin_hi", "bin_center", "mean_pred", "mean_obs"}
    header = "\t".join(cols)
    tsv_rows = []
    for r in rows:
        tsv_rows.append("\t".join([
            chrom,
            f"{r['bin_lo']:.8f}", f"{r['bin_hi']:.8f}", f"{r['bin_center']:.8f}",
            str(r["n_positions"]),
            "nan" if not np.isfinite(r["mean_pred"]) else f"{r['mean_pred']:.8f}",
            "nan" if not np.isfinite(r["mean_obs"])  else f"{r['mean_obs']:.8f}",
        ]))
    return header, tsv_rows


def format_coverage_calibration_tsv(chrom, rows):
    """TSV for coverage-stratified calibration."""
    cols = ["chrom", "coverage_bin", "n_positions", "mean_pred", "mean_obs", "mae", "pearson_r"]
    header = "\t".join(cols)
    tsv_rows = []
    for r in rows:
        def _f(v):
            try:
                return "nan" if not np.isfinite(float(v)) else f"{float(v):.8f}"
            except (TypeError, ValueError):
                return "nan"
        tsv_rows.append("\t".join([
            chrom, r["coverage_bin"], str(r["n_positions"]),
            _f(r["mean_pred"]), _f(r["mean_obs"]), _f(r["mae"]), _f(r["pearson_r"]),
        ]))
    return header, tsv_rows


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
