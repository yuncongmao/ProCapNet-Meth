"""On-the-fly methylation dataset for MethylBPNet Phase 1."""

import gzip
import os

import numpy as np
import pandas as pd
import pyBigWig
import torch
from pyfaidx import Fasta

from data_loading import one_hot_encode


def load_anchors_bed(path):
    """Load 3+ column BED; return DataFrame with chrom, start, end, summit."""
    if path.endswith(".gz"):
        df = pd.read_csv(
            path,
            sep="\t",
            header=None,
            usecols=[0, 1, 2],
            names=["chrom", "start", "end"],
            compression="gzip",
        )
    else:
        df = pd.read_csv(
            path,
            sep="\t",
            header=None,
            usecols=[0, 1, 2],
            names=["chrom", "start", "end"],
        )
    df["summit"] = ((df["start"] + df["end"]) // 2).astype(int)
    return df


class MethylationDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        anchors_df,
        genome_fa,
        k_bw_path,
        n_bw_path,
        mask_bw_path,
        in_window=2114,
        out_window=1000,
        max_jitter=200,
        reverse_complement=True,
        random_state=None,
    ):
        self.anchors = anchors_df.reset_index(drop=True)
        self.genome_fa = genome_fa
        self.k_bw_path = k_bw_path
        self.n_bw_path = n_bw_path
        self.mask_bw_path = mask_bw_path
        self.in_window = in_window
        self.out_window = out_window
        self.max_jitter = max_jitter
        self.reverse_complement = reverse_complement
        self.rng = np.random.RandomState(random_state)

        self.seq_flank = (in_window - out_window) // 2
        self.fasta = None
        self.k_bw = None
        self.n_bw = None
        self.mask_bw = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["fasta"] = None
        state["k_bw"] = None
        state["n_bw"] = None
        state["mask_bw"] = None
        return state

    def _ensure_open(self):
        if self.fasta is None:
            self.fasta = Fasta(
                self.genome_fa,
                as_raw=True,
                sequence_always_upper=True,
            )
        if self.k_bw is None:
            self.k_bw = pyBigWig.open(self.k_bw_path)
        if self.n_bw is None:
            self.n_bw = pyBigWig.open(self.n_bw_path)
        if self.mask_bw is None:
            self.mask_bw = pyBigWig.open(self.mask_bw_path)

    def set_random_seed(self, seed):
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.anchors)

    def _get_seq_onehot(self, chrom, summit, jitter):
        center = summit + jitter
        out_start = center - self.out_window // 2
        seq_start = out_start - self.seq_flank
        seq_end = seq_start + self.in_window
        chrom_len = len(self.fasta[chrom])
        seq_start = max(0, seq_start)
        seq_end = min(chrom_len, seq_end)
        seq = str(self.fasta[chrom][seq_start:seq_end])
        ohe = one_hot_encode(seq, dtype="float32").T
        if ohe.shape[1] < self.in_window:
            pad = self.in_window - ohe.shape[1]
            ohe = np.pad(ohe, ((0, 0), (0, pad)), mode="constant")
        elif ohe.shape[1] > self.in_window:
            ohe = ohe[:, : self.in_window]
        return ohe, out_start

    def _get_tracks(self, chrom, out_start):
        out_end = out_start + self.out_window
        k = np.nan_to_num(
            self.k_bw.values(chrom, out_start, out_end, numpy=True), nan=0.0
        ).astype(np.float32)
        n = np.nan_to_num(
            self.n_bw.values(chrom, out_start, out_end, numpy=True), nan=0.0
        ).astype(np.float32)
        mask_vals = np.nan_to_num(
            self.mask_bw.values(chrom, out_start, out_end, numpy=True), nan=0.0
        )
        mask = (mask_vals > 0).astype(bool)
        if len(k) < self.out_window:
            pad = self.out_window - len(k)
            k = np.pad(k, (0, pad))
            n = np.pad(n, (0, pad))
            mask = np.pad(mask, (0, pad), constant_values=False)
        return np.stack([k, n], axis=0), mask

    def __getitem__(self, idx):
        self._ensure_open()
        row = self.anchors.iloc[idx]
        chrom = row["chrom"]
        summit = int(row["summit"])
        jitter = self.rng.randint(-self.max_jitter, self.max_jitter + 1)
        seq, out_start = self._get_seq_onehot(chrom, summit, jitter)
        y_true, mask = self._get_tracks(chrom, out_start)

        if self.reverse_complement and self.rng.rand() > 0.5:
            seq = seq[:, ::-1].copy()
            y_true = y_true[:, ::-1].copy()
            mask = mask[::-1].copy()

        return (
            torch.tensor(seq, dtype=torch.float32),
            torch.tensor(y_true, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.bool),
        )

    def close(self):
        if self.fasta is not None and hasattr(self.fasta, "close"):
            self.fasta.close()
        if self.k_bw is not None:
            self.k_bw.close()
        if self.n_bw is not None:
            self.n_bw.close()
        if self.mask_bw is not None:
            self.mask_bw.close()


def collate_methylation(batch):
    seqs, ys, masks = zip(*batch)
    return (
        torch.stack(seqs),
        torch.stack(ys),
        torch.stack(masks),
    )
