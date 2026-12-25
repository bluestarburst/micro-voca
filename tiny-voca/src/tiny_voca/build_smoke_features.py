"""Build a tiny local feature tree for ConvNeXt Phase-1 smoke training.

Uses existing v4 annotations + HF parquet audio so we do not need the remote
``/workspace/.../features-all`` tree. Windows-safe (no fcntl).
"""

from __future__ import annotations

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .config import Config
from .prepare import extract


def load_annotation_rows(path: Path, limit_per_speaker: int) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            groups[row["speaker"]].append(row)
    selected: list[dict] = []
    for offset in range(limit_per_speaker):
        for speaker in sorted(groups):
            if offset < len(groups[speaker]):
                selected.append(groups[speaker][offset])
    return selected


def index_parquet(paths: list[Path]) -> dict[str, tuple[Path, int]]:
    """Map utterance id -> (parquet path, row group-ish scan via iterative batches).

    Built once by scanning; for smoke sizes this is fine.
    """
    import pyarrow.parquet as pq

    index: dict[str, tuple[Path, dict]] = {}
    for path in paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=64, columns=["id", "audio", "sample_rate", "voice_id"]):
            for row in batch.to_pylist():
                index[row["id"]] = (path, row)
    return index


def write_features(rows: list[dict], parquet_index: dict, root: Path, config: Config) -> list[dict]:
    root.mkdir(parents=True, exist_ok=True)
    kept = []
    for row in rows:
        entry = parquet_index.get(row["id"])
        if entry is None:
            continue
        _, record = entry
        audio = record["audio"]
        if not isinstance(audio, dict) or audio.get("bytes") is None:
            continue
        wave, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if sr != config.sample_rate:
            import librosa
            wave = librosa.resample(wave, orig_sr=sr, target_sr=config.sample_rate)
        try:
            features = extract(wave.astype(np.float32), config)
        except ValueError:
            continue
        frames = int(features["mel"].shape[0])
        if frames != row["frames"]:
            # Annotation was produced from the cloud feature tree; if pyin/hop
            # rounding differs, skip rather than poison training.
            continue
        out = root / row["path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: features[k].contiguous() for k in ("wave", "mel", "prosody")}, out)
        kept.append(row)
        print(json.dumps({"wrote": row["id"], "frames": frames, "path": row["path"]}), flush=True)
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("data/hf-dataset/annotations/v4"))
    parser.add_argument("--parquet-glob", type=Path, default=Path("data/hf-dataset/data"))
    parser.add_argument("--output-features", type=Path, default=Path("data/smoke_features"))
    parser.add_argument("--output-annotations", type=Path, default=Path("data/smoke_annotations"))
    parser.add_argument("--train-per-speaker", type=int, default=48)
    parser.add_argument("--val-per-speaker", type=int, default=8)
    args = parser.parse_args()
    config = Config()
    train_rows = load_annotation_rows(args.annotations / "train.jsonl", args.train_per_speaker)
    val_rows = load_annotation_rows(args.annotations / "validation.jsonl", args.val_per_speaker)
    needed = {r["id"] for r in train_rows + val_rows}
    # Only scan parquet shards that annotation paths mention, else all train/val.
    shard_names = {Path(r["path"]).parts[2] + ".parquet" if len(Path(r["path"]).parts) > 2 else None for r in train_rows + val_rows}
    # path pattern: b1/shards/train-03f67f5e3a8a/train/<hash>.pt
    parquet_files = []
    for row in train_rows + val_rows:
        parts = Path(row["path"]).parts
        if len(parts) >= 3:
            name = parts[2] + ".parquet"
            candidate = args.parquet_glob / name
            if candidate.exists():
                parquet_files.append(candidate)
    parquet_files = sorted(set(parquet_files))
    if not parquet_files:
        parquet_files = sorted(args.parquet_glob.glob("train-*.parquet")) + sorted(args.parquet_glob.glob("validation-*.parquet"))
    print(json.dumps({"parquet_files": len(parquet_files), "needed": len(needed)}), flush=True)
    index = index_parquet(parquet_files)
    index = {k: v for k, v in index.items() if k in needed}
    print(json.dumps({"indexed": len(index)}), flush=True)

    kept_train = write_features(train_rows, index, args.output_features, config)
    kept_val = write_features(val_rows, index, args.output_features, config)
    if len(kept_train) < 8 or len(kept_val) < 4:
        raise SystemExit(f"too few smoke utterances prepared: train={len(kept_train)} val={len(kept_val)}")

    meta = json.loads((args.annotations / "annotations.json").read_text())
    meta = dict(meta)
    meta["acoustic_root"] = str(args.output_features.resolve())
    meta["smoke"] = {
        "train": len(kept_train),
        "validation": len(kept_val),
        "source_annotations": str(args.annotations.resolve()),
    }
    args.output_annotations.mkdir(parents=True, exist_ok=True)
    (args.output_annotations / "annotations.json").write_text(json.dumps(meta, indent=2) + "\n")
    for name, rows in (("train", kept_train), ("validation", kept_val)):
        with (args.output_annotations / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"smoke_train": len(kept_train), "smoke_validation": len(kept_val),
                      "features": str(args.output_features), "annotations": str(args.output_annotations)}), flush=True)


if __name__ == "__main__":
    main()
