"""After convnext_scratch finishes, launch small_transformer, then Phase 3 readout.

Exits with an error when convnext_scratch dies first, instead of waiting forever.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tiny_voca.runlock import TrainingStopped, wait_until_finished

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / "runs" / "convnext_scratch_104k"
SMALL = ROOT / "runs" / "small_transformer_104k"
TARGET = 104737
PY = ROOT / ".venv" / "Scripts" / "python.exe"


def last_step(run: Path) -> int:
    path = run / "metrics.jsonl"
    if not path.exists():
        return 0
    step = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        step = max(step, int(row.get("step", 0)))
    return step


def train_finished(run: Path) -> bool:
    return last_step(run) >= TARGET and (run / "inference.pt").exists()


def launch_small_transformer() -> None:
    SMALL.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["DIZIONE_DATA"] = str(ROOT / "weights" / "phonemizer")
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    args = [
        str(PY), "-u", "-m", "tiny_voca.train",
        "--train", "data/annotations_local/train.jsonl",
        "--validation", "data/annotations_local/validation.jsonl",
        "--output", "runs/small_transformer_104k",
        "--arch", "small_transformer",
        "--frontend", "own",
        "--steps", "104737",
        "--gan-start", "8000",
        "--gan-ramp", "3000",
        "--keep-every", "10000",
        "--save-every", "1000",
        "--log-every", "50",
        "--validation-size", "64",
        "--freerun-val", "eval_sets/val_50.jsonl",
        "--utmos-every", "10000",
        "--utmos-min-at-40k", "3.6",
        "--tensorboard",
        "--max-seconds", "43200",
        "--device", "cuda",
        "--batch-frames", "9000",
        "--max-batch", "32",
        "--seed", "20261113",
    ]
    if (SMALL / "last.pt").exists() and last_step(SMALL) < TARGET:
        args += ["--resume", "runs/small_transformer_104k/last.pt"]
    out = open(SMALL / "train.out.log", "a", encoding="utf-8")
    err = open(SMALL / "train.err.log", "a", encoding="utf-8")
    print("[watch3] launching small_transformer", flush=True)
    proc = subprocess.Popen(args, cwd=str(ROOT), env=env, stdout=out, stderr=err)
    proc.wait()
    out.close()
    err.close()
    if proc.returncode != 0:
        raise SystemExit(f"small_transformer exited {proc.returncode}")


def main() -> None:
    try:
        wait_until_finished(SCRATCH, lambda: train_finished(SCRATCH),
                            report=lambda: print(f"[watch3] scratch_step={last_step(SCRATCH)}", flush=True))
    except TrainingStopped as stopped:
        raise SystemExit(f"[watch3] {stopped}")
    print("[watch3] scratch done", flush=True)
    if not train_finished(SMALL):
        launch_small_transformer()
    print("[watch3] launching phase3_readout", flush=True)
    subprocess.check_call([str(PY), "-u", "-m", "tiny_voca.phase3_readout"], cwd=str(ROOT), env=os.environ.copy())


if __name__ == "__main__":
    main()
