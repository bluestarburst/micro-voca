"""
Unified experiment logger:
  - Always writes append-only JSONL to <run_dir>/metrics.jsonl (source of truth for figures)
  - Always logs scalars + 24 kHz audio samples to TensorBoard (<run_dir>/tb)
  - Optionally mirrors scalars to Weights & Biases only when enabled & WANDB_API_KEY is set
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter


class MetricsLogger:
    def __init__(
        self,
        run_dir: str | Path,
        config: Optional[dict] = None,
        use_wandb: bool = False,
        wandb_project: str = "convnext-voca",
    ):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # Optional separate JSONL so we never collide with train.py's metrics.jsonl.
        self.jsonl_path = self.run_dir / "logger_metrics.jsonl"
        self.write_jsonl = True
        self.tb = SummaryWriter(log_dir=str(self.run_dir / "tb"))
        self.t0 = time.time()

        if config is not None:
            serializable = {k: (str(v) if isinstance(v, Path) else v) for k, v in config.items()}
            (self.run_dir / "logger_config.json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")

        self.wandb = None
        if use_wandb:
            if not os.environ.get("WANDB_API_KEY"):
                print("[MetricsLogger] W&B requested but WANDB_API_KEY unset; TensorBoard only.", flush=True)
            else:
                try:
                    import wandb

                    wandb.init(
                        project=wandb_project,
                        dir=str(self.run_dir),
                        config=config or {},
                        resume="allow",
                        name=self.run_dir.name,
                    )
                    self.wandb = wandb
                except Exception as exc:
                    print(f"[MetricsLogger] W&B disabled ({exc}); continuing with JSONL + TensorBoard.", flush=True)
    def log_scalars(self, split: str, step: int, metrics: Dict[str, float]) -> None:
        record = {
            "split": split,
            "step": int(step),
            "wall_sec": round(time.time() - self.t0, 2),
            **{k: float(v) for k, v in metrics.items()},
        }
        if self.write_jsonl:
            with open(self.jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

        for k, v in metrics.items():
            self.tb.add_scalar(f"{split}/{k}", float(v), global_step=step)

        if self.wandb is not None:
            self.wandb.log({f"{split}/{k}": float(v) for k, v in metrics.items()}, step=step)

    def log_audio(self, tag: str, wav: torch.Tensor | np.ndarray, step: int, sr: int = 24000) -> None:
        if isinstance(wav, np.ndarray):
            wav_np = wav.astype(np.float32).reshape(-1)
            wav_t = torch.from_numpy(wav_np)
        else:
            wav_t = wav.detach().cpu().float().reshape(-1)
            wav_np = wav_t.numpy()
        peak = float(np.abs(wav_np).max()) if wav_np.size else 0.0
        if peak > 1.0:
            wav_np = wav_np / peak
            wav_t = torch.from_numpy(wav_np)
        self.tb.add_audio(tag, wav_t.reshape(1, -1), global_step=step, sample_rate=sr)
        if self.wandb is not None:
            self.wandb.log({tag: self.wandb.Audio(wav_np, sample_rate=sr)}, step=step)

    def close(self) -> None:
        self.tb.flush()
        self.tb.close()
        if self.wandb is not None:
            self.wandb.finish()
