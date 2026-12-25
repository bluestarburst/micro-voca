"""Dump sample-aligned (dsp_wav, gt_wav) pairs from a frozen tiny-voca checkpoint."""

from __future__ import annotations

import argparse
import io
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from tqdm import tqdm

from .aligned import aligned_synthesize
from .audio_index import build_index, discover_parquet
from .infer import load_model, match_frontend
from .text import set_frontend


def load_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def decode_flac_bytes(blob: bytes, sample_rate: int = 24000) -> torch.Tensor:
    arr, sr = sf.read(io.BytesIO(blob), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=-1).astype(np.float32)
    sr = int(sr)
    if sr != sample_rate:
        import librosa
        arr = librosa.resample(arr, orig_sr=sr, target_sr=sample_rate).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="annotations/v4/train.jsonl etc.")
    parser.add_argument("--parquet-roots", type=Path, nargs="+", required=True)
    parser.add_argument("--index", type=Path, default=Path("data/audio_index.json"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for smoke dumps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true", help="Reuse dsp/gt WAVs already on disk")
    args = parser.parse_args()

    os.environ.setdefault("TINY_VOCA_FRONTEND", "own")
    match_frontend(args.checkpoint)
    set_frontend("own")

    out = args.out_dir
    (out / "dsp").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)

    model = load_model(args.checkpoint, args.device)
    for p in model.parameters():
        p.requires_grad_(False)

    files = discover_parquet(args.parquet_roots)
    index = build_index(files, args.index)
    rows = load_manifest(args.manifest)
    if args.limit:
        rows = rows[: args.limit]

    # Group annotation rows by parquet file for sequential IO.
    by_file: dict[str, list[dict]] = defaultdict(list)
    missing = 0
    for row in rows:
        meta = index.get(row["id"])
        if meta is None:
            missing += 1
            continue
        by_file[meta["file"]].append(row)

    hop = model.config.hop
    records = []
    skipped = missing
    for file_path, file_rows in tqdm(list(by_file.items()), desc=f"dump {args.manifest.name}"):
        table = pq.read_table(file_path, columns=["id", "audio", "sample_rate"])
        id_to_pos = {utt: i for i, utt in enumerate(table.column("id").to_pylist())}
        for row in file_rows:
            utt_id = row["id"]
            dsp_path = out / "dsp" / f"{utt_id}.wav"
            gt_path = out / "gt" / f"{utt_id}.wav"
            if args.skip_existing and dsp_path.exists() and gt_path.exists():
                info = sf.info(dsp_path)
                records.append(
                    {
                        "id": utt_id,
                        "voice": row["speaker"],
                        "text": row.get("text", ""),
                        "dsp_wav": str(dsp_path.resolve()),
                        "gt_wav": str(gt_path.resolve()),
                        "num_samples": int(info.frames),
                    }
                )
                continue

            pos = id_to_pos.get(utt_id)
            if pos is None:
                skipped += 1
                continue
            audio = table.column("audio")[pos].as_py()
            try:
                gt = decode_flac_bytes(audio["bytes"], model.config.sample_rate)
            except Exception:
                skipped += 1
                continue

            tokens = torch.tensor(row["tokens"], dtype=torch.long)
            stress = torch.tensor(row["stress"], dtype=torch.long)
            durations = torch.tensor(row["durations"], dtype=torch.long)
            speakers = torch.tensor([model.config.speakers.index(row["speaker"])], dtype=torch.long)
            expected = int(durations.sum()) * hop

            wave, lengths = aligned_synthesize(
                model, tokens, stress, durations, speakers, seed=args.seed + len(records)
            )
            dsp = wave[0, : int(lengths[0])].float().cpu()
            if abs(dsp.numel() - expected) > hop:
                skipped += 1
                continue
            n = min(dsp.numel(), gt.numel())
            if abs(dsp.numel() - gt.numel()) > hop and abs(expected - gt.numel()) > hop:
                skipped += 1
                continue
            n = min(n, expected, gt.numel(), dsp.numel())
            dsp = dsp[:n]
            gt = gt[:n]
            if n < model.config.sample_rate // 2 or float(dsp.abs().max()) < 1e-4:
                skipped += 1
                continue

            sf.write(dsp_path, dsp.numpy(), model.config.sample_rate, subtype="FLOAT")
            sf.write(gt_path, gt.numpy(), model.config.sample_rate, subtype="FLOAT")
            records.append(
                {
                    "id": utt_id,
                    "voice": row["speaker"],
                    "text": row.get("text", ""),
                    "dsp_wav": str(dsp_path.resolve()),
                    "gt_wav": str(gt_path.resolve()),
                    "num_samples": n,
                }
            )

    manifest_out = out / "pairs.jsonl"
    with manifest_out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(records)} pairs → {manifest_out} (skipped {skipped})")


if __name__ == "__main__":
    main()
