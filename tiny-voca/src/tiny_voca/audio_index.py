"""Build and query an id → waveform index over tiny-voca HF parquet shards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch


def discover_parquet(roots: list[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        files.extend(sorted(root.rglob("*.parquet")))
    return files


def build_index(parquet_files: list[Path], index_path: Path) -> dict[str, dict]:
    """Map utterance id → {file, row}. Writes JSON for reuse."""
    if index_path.exists():
        return json.loads(index_path.read_text(encoding="utf-8"))
    mapping: dict[str, dict] = {}
    for path in parquet_files:
        table = pq.read_table(path, columns=["id"])
        ids = table.column("id").to_pylist()
        for row, utt_id in enumerate(ids):
            if utt_id in mapping:
                raise ValueError(f"duplicate id {utt_id}")
            mapping[utt_id] = {"file": str(path.resolve()), "row": row}
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(mapping), encoding="utf-8")
    return mapping


def load_wave(index: dict[str, dict], utt_id: str, sample_rate: int = 24000) -> torch.Tensor:
    """Return mono float32 waveform tensor [T] at sample_rate."""
    import io
    import soundfile as sf

    meta = index[utt_id]
    table = pq.read_table(meta["file"], columns=["audio", "sample_rate"])
    row = table.slice(meta["row"], 1)
    audio = row.column("audio")[0].as_py()
    sr_meta = int(row.column("sample_rate")[0].as_py())
    if not isinstance(audio, dict) or "bytes" not in audio:
        raise ValueError(f"unexpected audio payload for {utt_id}")
    arr, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
    sr = int(sr or sr_meta)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1).astype(np.float32)
    if sr != sample_rate:
        import librosa
        arr = librosa.resample(arr, orig_sr=sr, target_sr=sample_rate).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr))
