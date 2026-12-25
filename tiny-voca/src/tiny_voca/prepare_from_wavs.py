"""Parallel acoustic feature extraction from local GT WAVs + existing annotations.

Writes feature tensors at the relative paths already listed in the annotation
manifests, so durations/phonemes stay untouched (no forced alignment).
Windows-safe; no fcntl. Uses threads by default (avoids CUDA torch spawn OOM).
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .config import Config

_CONFIG = None


def _get_config() -> Config:
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = Config()
    return _CONFIG


def extract_fast(wave: np.ndarray, config: Config) -> dict:
    """Same tensors/shapes as ``prepare.extract``, but F0 via ``librosa.yin``.

    ``pyin`` is ~2.5s/clip; ``yin`` is ~10ms and keeps the identical frame grid
    (``ceil(len/hop)``), so annotation durations still align.
    """
    import math
    import librosa

    c = config
    if wave.ndim != 1 or not np.isfinite(wave).all() or not wave.size:
        raise ValueError("expected finite mono audio")
    frames = math.ceil(len(wave) / c.hop)
    if frames < 1:
        raise ValueError("empty audio")
    if np.max(np.abs(wave)) > 1.01 or np.sqrt(np.mean(wave**2)) < 1e-5:
        raise ValueError("audio is clipped/out of range or effectively silent")
    wave = np.pad(wave, (0, frames * c.hop - len(wave))).astype(np.float32)
    spectrum = librosa.stft(wave, n_fft=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[:, :frames]
    filters = librosa.filters.mel(sr=c.sample_rate, n_fft=c.n_fft, n_mels=c.n_mels)
    mel = np.log(np.maximum(filters @ np.abs(spectrum) ** 2, 1e-5)).T
    f0 = librosa.yin(wave, fmin=c.f0_min, fmax=c.f0_max, sr=c.sample_rate,
                     frame_length=c.n_fft, hop_length=c.hop)[:frames]
    voiced = np.isfinite(f0) & (f0 > 0)
    f0 = np.where(voiced, f0, 200.0)
    pitch = np.where(voiced, np.log(np.maximum(f0, 1) / 200.0), 0)
    rms = librosa.feature.rms(y=wave, frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[0, :frames]
    prosody = np.stack((pitch.astype(np.float32), voiced.astype(np.float32), np.log(np.maximum(rms, 1e-5))), axis=-1)
    return {"wave": torch.from_numpy(wave), "mel": torch.from_numpy(mel.astype(np.float32)),
            "prosody": torch.from_numpy(prosody.astype(np.float32))}


def _worker(payload: dict) -> dict:
    config = _get_config()
    wav_path = Path(payload["wav"])
    out_path = Path(payload["out"])
    expected_frames = int(payload["frames"])
    wave, sr = sf.read(str(wav_path), dtype="float32")
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if sr != config.sample_rate:
        import librosa
        wave = librosa.resample(wave.astype(np.float32), orig_sr=sr, target_sr=config.sample_rate)
    features = extract_fast(wave.astype(np.float32), config)
    frames = int(features["mel"].shape[0])
    if frames != expected_frames:
        return {"id": payload["id"], "ok": False, "reason": f"frames {frames} != {expected_frames}"}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save({k: features[k].contiguous() for k in ("wave", "mel", "prosody")}, temporary)
    os.replace(temporary, out_path)
    return {"id": payload["id"], "ok": True, "frames": frames, "path": payload["rel"]}


def load_rows(manifest: Path) -> list[dict]:
    return [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("data/hf-dataset/annotations/v4"))
    parser.add_argument("--gt-root", type=Path, default=Path("data/vocoder_pairs"),
                        help="Contains train/gt and validation/gt WAV folders")
    parser.add_argument("--output-features", type=Path, default=Path("data/features-all"))
    parser.add_argument("--output-annotations", type=Path, default=Path("data/annotations_local"))
    parser.add_argument("--splits", nargs="+", default=["train", "validation"])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 2))
    parser.add_argument("--resume", action="store_true", help="Skip feature files that already exist with matching frames")
    args = parser.parse_args()

    config = _get_config()
    jobs: list[dict] = []
    kept_rows: dict[str, list[dict]] = {s: [] for s in args.splits}
    missing_wav = 0
    skipped = 0

    for split in args.splits:
        rows = load_rows(args.annotations / f"{split}.jsonl")
        gt_dir = args.gt_root / split / "gt"
        for row in rows:
            wav = gt_dir / f"{row['id']}.wav"
            if not wav.is_file():
                missing_wav += 1
                continue
            out = args.output_features / row["path"]
            if args.resume and out.is_file():
                try:
                    stored = torch.load(out, map_location="cpu", weights_only=True)
                    if stored["mel"].shape[0] == row["frames"]:
                        kept_rows[split].append(row)
                        skipped += 1
                        continue
                except Exception:
                    pass
            jobs.append({
                "id": row["id"],
                "wav": str(wav.resolve()),
                "out": str(out.resolve()),
                "rel": row["path"],
                "frames": row["frames"],
                "split": split,
                "row": row,
            })
            kept_rows[split].append(row)

    print(json.dumps({
        "jobs": len(jobs), "skipped_existing": skipped, "missing_wav": missing_wav,
        "workers": args.workers, "features": str(args.output_features), "pool": "threads",
    }), flush=True)
    if missing_wav:
        raise SystemExit(f"missing {missing_wav} GT wavs; aborting")

    failed = []
    done = 0
    if jobs:
        split_by_id = {j["id"]: j["split"] for j in jobs}
        # Drop non-picklable / unused fields before submit (threads don't need it, but keep payloads lean).
        payloads = [{k: v for k, v in j.items() if k not in ("row", "split")} for j in jobs]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_worker, payload): payload["id"] for payload in payloads}
            for fut in as_completed(futures):
                result = fut.result()
                done += 1
                if not result["ok"]:
                    failed.append(result)
                    sid = split_by_id[result["id"]]
                    kept_rows[sid] = [r for r in kept_rows[sid] if r["id"] != result["id"]]
                if done % 100 == 0 or done == len(jobs):
                    print(json.dumps({"progress": done, "total": len(jobs), "failed": len(failed)}), flush=True)

    if failed:
        print(json.dumps({"failed_examples": failed[:10], "failed_count": len(failed)}), flush=True)
        raise SystemExit(f"{len(failed)} features failed frame match; aborting annotation rewrite")

    meta = json.loads((args.annotations / "annotations.json").read_text())
    meta = dict(meta)
    meta["acoustic_root"] = str(args.output_features.resolve())
    meta["local_prepare"] = {
        "source_annotations": str(args.annotations.resolve()),
        "gt_root": str(args.gt_root.resolve()),
        "counts": {s: len(kept_rows[s]) for s in args.splits},
    }
    args.output_annotations.mkdir(parents=True, exist_ok=True)
    (args.output_annotations / "annotations.json").write_text(json.dumps(meta, indent=2) + "\n")
    for split, rows in kept_rows.items():
        with (args.output_annotations / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    for name in ("phonemes.jsonl", "summary.json", "test.jsonl"):
        src = args.annotations / name
        if src.exists():
            (args.output_annotations / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    import random
    sample = random.sample(kept_rows["train"], min(5, len(kept_rows["train"])))
    for row in sample:
        stored = torch.load(args.output_features / row["path"], map_location="cpu", weights_only=True)
        assert stored["mel"].shape[0] == row["frames"]
        assert torch.isfinite(stored["wave"]).all() and torch.isfinite(stored["mel"]).all()
        assert torch.isfinite(stored["prosody"]).all()

    print(json.dumps({
        "ok": True,
        "train": len(kept_rows.get("train", [])),
        "validation": len(kept_rows.get("validation", [])),
        "features": str(args.output_features.resolve()),
        "annotations": str(args.output_annotations.resolve()),
        "acoustic_fingerprint": config.acoustic_fingerprint,
    }), flush=True)


if __name__ == "__main__":
    main()
