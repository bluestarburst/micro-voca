"""Static-shape ONNX export helper (PowerShell-friendly)."""
from pathlib import Path

import torch
from vocos import Vocos

from tiny_voca.export_vocoder import VocosOnnxWrapper


def main() -> None:
    ckpt = Path("runs/vocos_finetune/best.pt")
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").eval()
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    vocos.load_state_dict(state["state_dict"])
    wrapper = VocosOnnxWrapper(vocos).eval()
    dummy = torch.randn(1, 100, 200)
    out = Path("runs/vocos_finetune/vocos_ft.onnx")
    try:
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(out),
            input_names=["mel"],
            output_names=["audio"],
            opset_version=18,
            dynamo=False,
        )
        print(f"wrote {out} size={out.stat().st_size}")
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            q = Path("runs/vocos_finetune/vocos_ft_int8.onnx")
            quantize_dynamic(str(out), str(q), weight_type=QuantType.QUInt8)
            print(f"wrote {q} size={q.stat().st_size}")
        except Exception as exc:  # noqa: BLE001
            print(f"INT8 failed: {exc}")
    except Exception as exc:  # noqa: BLE001
        print(f"ONNX failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
