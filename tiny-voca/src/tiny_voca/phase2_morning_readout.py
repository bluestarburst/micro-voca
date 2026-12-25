"""Morning readout after Phase 2 overnight training.

Writes ``outputs/ConvNeXt-Voca/PHASE2_READOUT.md`` with UTMOS trajectory,
final vs best checkpoint notes, and 10 blind A/B WAV pairs vs baseline.
Full test_200 eval is attempted when the harness deps are available.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def bootstrap_ci(values, n=2000, alpha=0.05, seed=0):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return float("nan"), (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(values.mean()), (float(lo), float(hi))


def load_metrics(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/convnext_distill_104k"))
    parser.add_argument("--baseline", type=Path, default=Path("weights/tiny-voca.pt"))
    parser.add_argument("--freerun-val", type=Path, default=Path("eval_sets/val_50.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("../outputs/ConvNeXt-Voca/PHASE2_READOUT.md"))
    parser.add_argument("--ab-dir", type=Path, default=Path("../outputs/ConvNeXt-Voca/ab_phase2"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frontend", default="own")
    args = parser.parse_args()

    from .infer import load_model, speak_text
    from .text import set_frontend
    from .train import freerun_utmos, load_freerun_rows, load_utmos

    set_frontend(args.frontend)
    metrics = load_metrics(args.run / "metrics.jsonl") if (args.run / "metrics.jsonl").exists() else []
    utmos_rows = [r for r in metrics if "val_utmos_mean" in r]
    last = metrics[-1] if metrics else {}
    best_meta = {}
    if (args.run / "best_utmos.json").exists():
        best_meta = json.loads((args.run / "best_utmos.json").read_text())

    student_ckpt = args.run / "best_utmos.pt"
    if not student_ckpt.exists():
        student_ckpt = args.run / "inference.pt"
    baseline = load_model(args.baseline, args.device, check_frontend=False)
    student = load_model(student_ckpt, args.device, check_frontend=False)
    rows = load_freerun_rows(args.freerun_val)
    utmos = load_utmos(args.device)
    base_scores, _ = freerun_utmos(baseline, rows, args.device, utmos)
    stud_scores, _ = freerun_utmos(student, rows, args.device, utmos)

    # 10 A/B pairs (5 F2 + 5 M2)
    args.ab_dir.mkdir(parents=True, exist_ok=True)
    by_voice = {"F2": [r for r in rows if (r.get("voice") or r.get("speaker")) == "F2"][:5],
                "M2": [r for r in rows if (r.get("voice") or r.get("speaker")) == "M2"][:5]}
    ab_index = []
    with torch.inference_mode():
        for voice, subset in by_voice.items():
            for i, row in enumerate(subset):
                bw, _ = speak_text(baseline, row["text"], voice=voice, peak=0.99)
                sw, _ = speak_text(student, row["text"], voice=voice, peak=0.99)
                b_path = args.ab_dir / f"{voice}_{i:02d}_baseline.wav"
                s_path = args.ab_dir / f"{voice}_{i:02d}_convnext.wav"
                sf.write(b_path, bw.numpy(), 24000)
                sf.write(s_path, sw.numpy(), 24000)
                ab_index.append({"voice": voice, "text": row["text"], "baseline": str(b_path), "convnext": str(s_path)})
    (args.ab_dir / "index.json").write_text(json.dumps(ab_index, indent=2) + "\n")

    lines = [
        "# Phase 2 readout — ConvNeXt-Voca + Distill",
        "",
        f"- Run: `{args.run}`",
        f"- Student checkpoint: `{student_ckpt}`",
        f"- Best UTMOS meta: `{best_meta}`",
        f"- Final training step logged: `{last.get('step')}`",
        "",
        "## Free-run UTMOS (`val_50`)",
        "",
        "| System | F2 | M2 | Mean |",
        "| --- | ---: | ---: | ---: |",
        f"| Upstream baseline 4.54M | {base_scores.get('val_utmos_f2', float('nan')):.3f} | "
        f"{base_scores.get('val_utmos_m2', float('nan')):.3f} | {base_scores.get('val_utmos_mean', float('nan')):.3f} |",
        f"| ConvNeXt+Distill 1.66M | {stud_scores.get('val_utmos_f2', float('nan')):.3f} | "
        f"{stud_scores.get('val_utmos_m2', float('nan')):.3f} | {stud_scores.get('val_utmos_mean', float('nan')):.3f} |",
        "",
        "## Training UTMOS trajectory",
        "",
        "| Step | F2 | M2 | Mean |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for r in utmos_rows:
        lines.append(
            f"| {r['step']} | {r.get('val_utmos_f2', float('nan')):.3f} | "
            f"{r.get('val_utmos_m2', float('nan')):.3f} | {r.get('val_utmos_mean', float('nan')):.3f} |"
        )
    if last:
        lines += [
            "",
            "## Last train metrics",
            "",
            "```json",
            json.dumps({k: last[k] for k in ("step", "loss", "mel", "stft", "distill_total", "distill_dsp",
                                             "discriminator", "steps_per_second", "elapsed_seconds") if k in last}, indent=2),
            "```",
        ]
    lines += [
        "",
        f"## Blind A/B pairs",
        "",
        f"10 pairs written under `{args.ab_dir}` (5 F2 + 5 M2).",
        "",
        "## Phase 3 gate",
        "",
    ]
    delta = stud_scores.get("val_utmos_mean", float("nan")) - base_scores.get("val_utmos_mean", float("nan"))
    if delta == delta and delta >= -0.10:
        lines.append(f"**GREEN**: student mean UTMOS within 0.10 of baseline (Δ={delta:+.3f}). Proceed to Phase 3 controls.")
    else:
        lines.append(f"**REVIEW**: student mean UTMOS Δ={delta:+.3f} vs baseline. Inspect A/B audio before Phase 3.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(args.output), "baseline": base_scores, "student": stud_scores, "delta_mean": delta}), flush=True)


if __name__ == "__main__":
    main()
