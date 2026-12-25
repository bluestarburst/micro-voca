"""Poll Phase 2 run until finished, then write PHASE2_READOUT.md."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

RUN = Path("runs/convnext_distill_104k")
TARGET = 104737
OUT = Path("../outputs/ConvNeXt-Voca/PHASE2_READOUT.md")


def last_step() -> int:
    path = RUN / "metrics.jsonl"
    if not path.exists():
        return 0
    step = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "split" in row:
            continue
        step = max(step, int(row.get("step", 0)))
        if row.get("early_stop"):
            return TARGET
    return step


def main() -> None:
    while True:
        step = last_step()
        print(f"[watch] step={step}", flush=True)
        if step >= TARGET and (RUN / "inference.pt").exists():
            break
        time.sleep(300)
    print("[watch] launching morning readout", flush=True)
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "tiny_voca.phase2_morning_readout",
            "--run",
            str(RUN),
            "--baseline",
            "weights/tiny-voca.pt",
            "--freerun-val",
            "eval_sets/val_50.jsonl",
            "--output",
            str(OUT.resolve()),
            "--ab-dir",
            str(Path("../outputs/ConvNeXt-Voca/ab_phase2").resolve()),
            "--device",
            "cuda",
            "--frontend",
            "own",
        ]
    )


if __name__ == "__main__":
    main()
