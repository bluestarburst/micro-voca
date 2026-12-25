"""Masked 1D ConvNeXt blocks for O(L) frame-level acoustic modeling.

Replaces frame-level Transformer self-attention with depthwise sliding-window
convolutions. Every op exports cleanly to ONNX FP32 / dynamic INT8.
"""

from __future__ import annotations

import torch
from torch import nn


class ConvNeXtBlock1D(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        kernel_size: int = 7,
        dilation: int = 1,
        layer_scale_init: float = 1e-2,
        dropout: float = 0.0,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        padding = (dilation * (kernel_size - 1)) // 2
        self.dwconv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=d_model,
        )
        self.norm = nn.LayerNorm(d_model, eps=1e-6)
        self.pwconv1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.pwconv2 = nn.Linear(d_ff, d_model)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(d_model))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: [B, T, C]; mask: [B, T] bool/float (1 = valid)."""
        residual = x
        if mask is not None:
            m = mask.unsqueeze(-1).to(dtype=x.dtype)
            x = x * m
        else:
            m = None

        x = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.pwconv2(x)
        x = residual + self.gamma * x
        if m is not None:
            x = x * m
        return x


class ConvNeXtFrameStack(nn.Module):
    """Drop-in replacement for ``Stack`` at the frame rate (same call signature)."""

    def __init__(self, channels: int, feedforward: int, dilations: tuple[int, ...], kernel: int = 7, dropout: float = 0.0):
        super().__init__()
        if not dilations:
            raise ValueError("dilations must be nonempty")
        self.blocks = nn.ModuleList(
            ConvNeXtBlock1D(channels, feedforward, kernel_size=kernel, dilation=d, dropout=dropout) for d in dilations
        )
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, mask=mask)
        out = self.norm(x)
        return out if mask is None else out * mask.unsqueeze(-1).to(dtype=out.dtype)
