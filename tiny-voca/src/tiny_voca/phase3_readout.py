"""Compact Phase 3 ablation readout vs baseline + Phase 2 distilled student."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .infer import load_model
from .text import set_frontend
from .train import freerun_utmos, load_freerun_rows, load_utmos


def utmos_traj(run: Path) -> list[tuple[int, float, float, float]]:
    path = run / "metrics.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "val_utmos_mean" in row:
            out.append((
                int(row["step"]),
                float(row["val_utmos_f2"]),
                float(row["val_utmos_m2"]),
                float(row["val_utmos_mean"]),
            ))
    return out


def pick_ckpt(run: Path) -> Path:
    best = run / "best_utmos.pt"
    if best.exists():
        return best
    return run / "inference.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("weights/tiny-voca.pt"))
    parser.add_argument("--distill", type=Path, default=Path("runs/convnext_distill_104k"))
    parser.add_argument("--scratch", type=Path, default=Path("runs/convnext_scratch_104k"))
    parser.add_argument("--small-trans", type=Path, default=Path("runs/small_transformer_104k"))
    parser.add_argument("--freerun-val", type=Path, default=Path("eval_sets/val_50.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("../outputs/ConvNeXt-Voca/PHASE3_READOUT.md"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frontend", default="own")
    args = parser.parse_args()

    set_frontend(args.frontend)
    rows = load_freerun_rows(args.freerun_val)
    utmos = load_utmos(args.device)

    systems = [
        ("Upstream baseline 4.54M", args.baseline),
        ("Small-Transformer ~1.76M scratch", pick_ckpt(args.small_trans)),
        ("ConvNeXt ~1.66M scratch", pick_ckpt(args.scratch)),
        ("ConvNeXt ~1.66M + Distill (Phase 2)", pick_ckpt(args.distill)),
    ]

    scores = {}
    for name, ckpt in systems:
        if not Path(ckpt).exists():
            scores[name] = {"val_utmos_f2": float("nan"), "val_utmos_m2": float("nan"), "val_utmos_mean": float("nan"),
                            "missing": True}
            continue
        model = load_model(ckpt, args.device, check_frontend=False)
        s, _ = freerun_utmos(model, rows, args.device, utmos)
        scores[name] = s

    lines = [
        "# Phase 3 readout — ablation controls",
        "",
        "Matched data / schedule / seed. Isolates (1) distillation and (2) ConvNeXt vs small Transformer.",
        "",
        "## Free-run UTMOS (`val_50`)",
        "",
        "| System | F2 | M2 | Mean |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, _ in systems:
        s = scores[name]
        if s.get("missing"):
            lines.append(f"| {name} | — | — | missing ckpt |")
        else:
            lines.append(
                f"| {name} | {s['val_utmos_f2']:.3f} | {s['val_utmos_m2']:.3f} | {s['val_utmos_mean']:.3f} |"
            )

    for label, run in (("ConvNeXt scratch", args.scratch), ("Small-Transformer", args.small_trans)):
        traj = utmos_traj(run)
        lines += ["", f"## {label} UTMOS trajectory", "", "| Step | F2 | M2 | Mean |", "| ---: | ---: | ---: | ---: |"]
        for step, f2, m2, mean in traj:
            lines.append(f"| {step} | {f2:.3f} | {m2:.3f} | {mean:.3f} |")

    base = scores[systems[0][0]].get("val_utmos_mean", float("nan"))
    distill = scores[systems[3][0]].get("val_utmos_mean", float("nan"))
    scratch = scores[systems[2][0]].get("val_utmos_mean", float("nan"))
    small = scores[systems[1][0]].get("val_utmos_mean", float("nan"))
    lines += [
        "",
        "## Takeaways",
        "",
        f"- Distill gain (ConvNeXt+Distill − scratch): **{(distill - scratch):+.3f}**",
        f"- Arch gain (ConvNeXt scratch − Small-Trans): **{(scratch - small):+.3f}**",
        f"- Distilled vs baseline: **{(distill - base):+.3f}**",
        "",
        "Phase 4 next: locked `test_200` + ONNX FP32/INT8 + length-scaling figure + A/B page.",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(args.output), "scores": {k: {a: float(b) for a, b in v.items() if a != "missing"}
                                                            for k, v in scores.items()}}), flush=True)


if __name__ == "__main__":
    main()
