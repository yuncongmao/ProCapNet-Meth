"""MethylBPNet Phase 1: single-head dilated CNN (no counts head)."""

import torch
import torch.nn.functional as F


class MethylationModel(torch.nn.Module):
    def __init__(
        self,
        n_filters=512,
        n_layers=8,
        trimming=(2114 - 1000) // 2,
        deconv_kernel_size=75,
    ):
        super().__init__()
        self.n_filters = n_filters
        self.n_layers = n_layers
        self.trimming = trimming or 2 ** n_layers
        self.deconv_kernel_size = deconv_kernel_size

        self.iconv = torch.nn.Conv1d(4, n_filters, kernel_size=21, padding=10)
        self.rconvs = torch.nn.ModuleList(
            [
                torch.nn.Conv1d(
                    n_filters,
                    n_filters,
                    kernel_size=3,
                    padding=2**i,
                    dilation=2**i,
                )
                for i in range(1, self.n_layers + 1)
            ]
        )
        self.fconv = torch.nn.Conv1d(
            n_filters,
            1,
            kernel_size=self.deconv_kernel_size,
            padding=self.deconv_kernel_size // 2,
        )
        self.relus = torch.nn.ModuleList(
            [torch.nn.ReLU() for _ in range(self.n_layers + 1)]
        )

    def forward(self, X):
        start, end = self.trimming, X.shape[2] - self.trimming
        X = self.relus[0](self.iconv(X))
        for i in range(self.n_layers):
            X_conv = self.relus[i + 1](self.rconvs[i](X))
            X = torch.add(X, X_conv)
        X = X[:, :, start:end]
        return self.fconv(X).squeeze(1)
