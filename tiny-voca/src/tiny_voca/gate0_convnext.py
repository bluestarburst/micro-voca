"""Phase 0 Gate checks for ConvNeXt-Voca.

Verifies parameter counts, baseline weight load + audio identity, ConvNeXt
padding-mask isolation, and ONNX FP32 / dynamic INT8 export.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import preset_config
from .convnext import ConvNeXtBlock1D
from .export import export, example_inputs
from .infer import load_model
from .model import TinyVoca


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def check_param_counts() -> dict:
    counts = {}
    for name in ("baseline", "small_transformer", "convnext_small"):
        model = TinyVoca(preset_config(name))
        counts[name] = count_params(model)
        print(json.dumps({"arch": name, "params": counts[name]}), flush=True)
    if counts["baseline"] != 4_537_291:
        raise AssertionError(f"baseline params {counts['baseline']} != 4,537,291")
    if not 1_500_000 <= counts["small_transformer"] <= 2_000_000:
        raise AssertionError(f"small_transformer params out of band: {counts['small_transformer']}")
    if not 1_400_000 <= counts["convnext_small"] <= 2_000_000:
        raise AssertionError(f"convnext_small params out of band: {counts['convnext_small']}")
    return counts


@torch.inference_mode()
def check_baseline_load(checkpoint: Path) -> None:
    model = load_model(checkpoint, "cpu", check_frontend=False)
    n = count_params(model)
    if n != 4_537_291:
        raise AssertionError(f"loaded baseline params {n} != 4,537,291")
    tokens = torch.tensor([[1, 10, 20, 30, 40, 2]], dtype=torch.long)
    stress = torch.zeros_like(tokens)
    lengths = torch.tensor([tokens.shape[1]])
    speakers = torch.tensor([0])
    wave_a, _, _ = model.synthesize(tokens, stress, lengths, speakers, seed=0)
    wave_b, _, _ = model.synthesize(tokens, stress, lengths, speakers, seed=0)
    if not torch.equal(wave_a, wave_b):
        raise AssertionError("baseline synthesize is not deterministic for fixed seed")
    # Second load must be bit-identical.
    model2 = load_model(checkpoint, "cpu", check_frontend=False)
    wave_c, _, _ = model2.synthesize(tokens, stress, lengths, speakers, seed=0)
    if not torch.equal(wave_a, wave_c):
        raise AssertionError("reloaded baseline audio differs")
    print(json.dumps({"baseline_load": "ok", "samples": int(wave_a.shape[-1])}), flush=True)


def check_mask_isolation() -> None:
    block = ConvNeXtBlock1D(64, 128, kernel_size=7, dilation=2)
    block.eval()
    torch.manual_seed(0)
    x = torch.randn(2, 40, 64)
    mask = torch.zeros(2, 40, dtype=torch.bool)
    mask[0, :30] = True
    mask[1, :20] = True
    with torch.no_grad():
        y0 = block(x, mask)
        x_mut = x.clone()
        x_mut[0, 30:] = torch.randn_like(x_mut[0, 30:])
        x_mut[1, 20:] = torch.randn_like(x_mut[1, 20:])
        y1 = block(x_mut, mask)
    delta0 = (y0[0, :30] - y1[0, :30]).abs().max().item()
    delta1 = (y0[1, :20] - y1[1, :20]).abs().max().item()
    if delta0 != 0.0 or delta1 != 0.0:
        raise AssertionError(f"padding leak into valid frames: {delta0}, {delta1}")
    # Full stack path on TinyVoca.
    model = TinyVoca(preset_config("convnext_small")).eval()
    tokens = torch.tensor([[1, 5, 6, 7, 8, 2], [1, 9, 10, 2, 0, 0]], dtype=torch.long)
    stress = torch.zeros_like(tokens)
    lengths = torch.tensor([6, 4])
    speakers = torch.tensor([0, 1])
    hidden, token_mask = model.encode(tokens, stress, lengths, speakers)
    durations = torch.tensor([[2, 3, 2, 2, 3, 2], [2, 2, 2, 2, 0, 0]], dtype=torch.long)
    frames, frame_mask, _ = model.expand(hidden, durations, token_mask, speakers)
    with torch.no_grad():
        out0 = model.prosody_stack(frames, frame_mask)
        frames_mut = frames.clone()
        frames_mut = frames_mut + (~frame_mask).unsqueeze(-1).to(frames.dtype) * torch.randn_like(frames_mut)
        out1 = model.prosody_stack(frames_mut, frame_mask)
        valid = frame_mask.unsqueeze(-1).expand_as(out0)
        delta = (out0 - out1).abs()[valid].max().item()
    if delta != 0.0:
        raise AssertionError(f"frame stack padding leak: {delta}")
    print(json.dumps({"mask_isolation": "ok"}), flush=True)


def check_onnx_export(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = TinyVoca(preset_config("convnext_small")).eval()
    fp32 = output_dir / "convnext_small_gate0.onnx"
    export(model, fp32, optimized=False)
    import onnxruntime as ort

    session = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    tokens, stress, voice, speed, pitch_shift, pitch_range = example_inputs(16)
    feeds = {
        "tokens": tokens.numpy(),
        "stress": stress.numpy(),
        "voice": voice.numpy(),
        "speed": speed.numpy(),
        "pitch_shift": pitch_shift.numpy(),
        "pitch_range": pitch_range.numpy(),
    }
    audio, durations = session.run(None, feeds)
    if not np.isfinite(audio).all():
        raise AssertionError("ONNX FP32 produced non-finite audio")
    print(json.dumps({"onnx_fp32": "ok", "audio_shape": list(audio.shape), "path": str(fp32)}), flush=True)

    # Dynamic INT8 quantization (weight-only) — same ops must remain supported.
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8 = output_dir / "convnext_small_gate0.int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    session_i = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    audio_i, _ = session_i.run(None, feeds)
    if not np.isfinite(audio_i).all():
        raise AssertionError("ONNX INT8 produced non-finite audio")
    print(json.dumps({"onnx_int8": "ok", "path": str(int8)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/tiny-voca.pt"))
    parser.add_argument("--onnx-dir", type=Path, default=Path("runs/gate0_convnext"))
    args = parser.parse_args()
    counts = check_param_counts()
    check_baseline_load(args.checkpoint)
    check_mask_isolation()
    check_onnx_export(args.onnx_dir)
    summary = {"gate0": "PASS", "params": counts}
    (args.onnx_dir / "gate0_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
