"""Export fine-tuned Vocos backbone+head to FP32/INT8 ONNX and TorchScript."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from vocos import Vocos


class VocosOnnxWrapper(nn.Module):
    """mel → waveform with a real-valued overlap-add ISTFT (ONNX-friendly)."""

    def __init__(self, vocos: Vocos):
        super().__init__()
        self.backbone = vocos.backbone
        self.head_out = vocos.head.out
        n_fft = int(vocos.head.istft.n_fft)
        hop = int(vocos.head.istft.hop_length)
        win = int(vocos.head.istft.win_length)
        self.n_fft = n_fft
        self.hop_length = hop
        self.win_length = win
        self.pad = (win - hop) // 2
        window = vocos.head.istft.window.detach().float().clone()
        self.register_buffer("window", window)

        # Real IDFT basis for onesided rFFT bins → length-n_fft frames.
        # x[n] = (1/N) * (re[0] + (-1)^n re[N/2] + 2 sum_k (re[k] cos + imag[k] sin))
        n = torch.arange(n_fft, dtype=torch.float32)
        k = torch.arange(n_fft // 2 + 1, dtype=torch.float32)
        ang = 2.0 * torch.pi * torch.outer(n, k) / n_fft
        cos_b = torch.cos(ang)  # [n_fft, F]
        sin_b = torch.sin(ang)
        cos_b = cos_b.clone()
        sin_b = sin_b.clone()
        cos_b[:, 1:-1] *= 2.0
        sin_b[:, 1:-1] *= 2.0
        cos_b /= float(n_fft)
        sin_b /= float(n_fft)
        self.register_buffer("cos_b", cos_b)
        self.register_buffer("sin_b", sin_b)

    def _istft_real(self, real: torch.Tensor, imag: torch.Tensor) -> torch.Tensor:
        # real/imag: [B, F, T] → frames [B, n_fft, T]
        # frame = cos_b @ real - sin_b @ imag
        frames = torch.einsum("nf,bft->bnt", self.cos_b, real) - torch.einsum("nf,bft->bnt", self.sin_b, imag)
        frames = frames * self.window[None, :, None]
        b, _, t = frames.shape
        output_size = (t - 1) * self.hop_length + self.win_length
        y = F.fold(
            frames,
            output_size=(1, output_size),
            kernel_size=(1, self.win_length),
            stride=(1, self.hop_length),
        )[:, 0, 0, self.pad : -self.pad]
        window_sq = self.window.square().expand(b, t, -1).transpose(1, 2)
        envelope = F.fold(
            window_sq,
            output_size=(1, output_size),
            kernel_size=(1, self.win_length),
            stride=(1, self.hop_length),
        )[:, 0, 0, self.pad : -self.pad]
        return y / envelope.clamp_min(1e-8)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.backbone(mel)
        x = self.head_out(x).transpose(1, 2)
        mag, phase = x.chunk(2, dim=1)
        mag = torch.exp(mag).clamp(max=1e2)
        real = mag * torch.cos(phase)
        imag = mag * torch.sin(phase)
        return self._istft_real(real, imag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pretrained", default="charactr/vocos-mel-24khz")
    parser.add_argument("--fp32-out", type=Path, required=True)
    parser.add_argument("--int8-out", type=Path, required=True)
    parser.add_argument("--torchscript-out", type=Path, default=None)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    vocos = Vocos.from_pretrained(args.pretrained).eval()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    vocos.load_state_dict(state["state_dict"])
    wrapper = VocosOnnxWrapper(vocos).eval()
    dummy = torch.randn(1, 100, 200)

    args.fp32_out.parent.mkdir(parents=True, exist_ok=True)
    ts_path = args.torchscript_out or args.fp32_out.with_suffix(".ts")
    with torch.inference_mode():
        traced = torch.jit.trace(wrapper, dummy)
    traced.save(str(ts_path))
    print(f"wrote {ts_path}")

    try:
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(args.fp32_out),
            input_names=["mel"],
            output_names=["audio"],
            dynamic_axes={"mel": {2: "frames"}, "audio": {1: "samples"}},
            opset_version=args.opset,
            dynamo=False,
        )
        print(f"wrote {args.fp32_out}")
    except Exception as exc:
        print(f"ONNX FP32 export failed ({exc}); TorchScript still available at {ts_path}")
        return

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(args.fp32_out), str(args.int8_out), weight_type=QuantType.QUInt8)
        print(f"wrote {args.int8_out}")
    except Exception as exc:
        print(f"INT8 quant failed ({exc}); FP32 export still available")


if __name__ == "__main__":
    main()
