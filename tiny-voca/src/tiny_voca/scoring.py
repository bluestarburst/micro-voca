"""UTMOS and Whisper WER for each utterance of an evaluation set, cached on disk.

Scoring one system on ``test_200`` means speaking 200 sentences and transcribing
them on the CPU. The scores are kept per utterance under a key made from the
*contents* of everything that decides them: the checkpoint or ONNX file, the
evaluation sentences, the front end, the scorers and their settings, the device,
the library versions and the source files used. A change in any of them is a new
key, so an old score is never returned for a new checkpoint that has the same
file name.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

from .infer import load_model, speak_text
from .text import frontend, frontend_fingerprint, frontend_runtime, phonemize

UTMOS = ("tarepan/SpeechMOS:v1.2.0", "utmos22_strong")
ASR = {"model": "small.en", "device": "cpu", "compute_type": "int8", "beam_size": 1, "language": "en"}
VOICES = ("F2", "M2")
# Every module that turns a sentence into audio, and this one, which scores it.
SOURCES = ("scoring.py", "infer.py", "text.py", "model.py", "convnext.py", "config.py")
PACKAGES = ("torch", "torchaudio", "faster-whisper", "ctranslate2", "librosa", "jiwer", "onnxruntime", "numpy")


def load_utmos(device):
    return torch.hub.load(*UTMOS, trust_repo=True).to(device).eval()


def load_asr():
    """The Whisper model, or None (with a note) when it cannot be loaded."""
    try:
        from faster_whisper import WhisperModel

        return WhisperModel(ASR["model"], device=ASR["device"], compute_type=ASR["compute_type"])
    except Exception as exc:
        print(json.dumps({"asr_unavailable": str(exc)}), flush=True)
        return None


def score_utmos(model, wave: torch.Tensor, device: str) -> float:
    import torchaudio

    audio = wave.unsqueeze(0).to(device)
    audio = torchaudio.functional.resample(audio, 24000, 16000)
    return float(model(audio, 16000).item())


def whisper_wer(asr, text: str, wave: np.ndarray) -> float | None:
    if asr is None:
        return None

    import librosa
    from jiwer import wer

    audio = wave.astype(np.float32)
    audio = librosa.resample(audio, orig_sr=24000, target_sr=16000)
    segments, _ = asr.transcribe(audio, language=ASR["language"], beam_size=ASR["beam_size"])
    hyp = " ".join(s.text for s in segments).strip().lower()
    ref = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", text.lower())).strip()
    hyp = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", hyp)).strip()
    if not ref:
        return None
    return float(wer(ref, hyp)) * 100.0


def ort_session(path: Path, threads: int):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def onnx_feeds(text: str, voice: str) -> dict:
    phones = phonemize(text)
    return {
        "tokens": np.asarray([phones.ids], dtype=np.int64),
        "stress": np.asarray([phones.stress], dtype=np.int64),
        "voice": np.asarray([0 if voice == "F2" else 1], dtype=np.int64),
        "speed": np.asarray([1.0], dtype=np.float32),
        "pitch_shift": np.asarray([0.0], dtype=np.float32),
        "pitch_range": np.asarray([1.0], dtype=np.float32),
    }


def score_rows(speak, rows: list[dict], device: str, utmos_model, asr, label: dict) -> dict:
    """``{voice: {"ids", "utmos", "wer"}}`` for the audio that ``speak(text, voice)`` returns."""
    per = {voice: {"utmos": [], "wer": [], "ids": []} for voice in VOICES}
    for i, row in enumerate(rows):
        voice = row["voice"]
        wave = speak(row["text"], voice)
        per[voice]["ids"].append(row["id"])
        if utmos_model is not None:
            per[voice]["utmos"].append(score_utmos(utmos_model, wave, device))
        if asr is not None:
            w = whisper_wer(asr, row["text"], wave.numpy())
            if w is not None:
                per[voice]["wer"].append(w)
        if (i + 1) % 25 == 0:
            print(json.dumps({**label, "progress": i + 1, "total": len(rows)}), flush=True)
    return per


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def score_key(kind: str, model: Path, rows: list[dict], device: str, with_utmos: bool, with_asr: bool, threads: int | None = None) -> dict:
    """Everything that decides the scores of ``model`` on ``rows``, as JSON data."""
    sentences = json.dumps([[r["id"], r["voice"], r["text"]] for r in rows], ensure_ascii=False)
    here = Path(__file__).parent
    return {
        "kind": kind,
        "model_sha256": file_digest(model),
        "rows_sha256": hashlib.sha256(sentences.encode("utf-8")).hexdigest(),
        "n_rows": len(rows),
        "frontend": [frontend(), frontend_fingerprint(), frontend_runtime()],
        "device": str(device),
        "threads": threads,
        "utmos": list(UTMOS) if with_utmos else None,
        "asr": ASR if with_asr else None,
        "packages": {name: _version(name) for name in PACKAGES},
        # Line endings differ between checkouts of the same source.
        "sources": {name: hashlib.sha256((here / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for name in SOURCES},
    }


def cached(cache_dir: Path | None, key: dict, compute):
    """``compute()``, or its result from an earlier call with an equal ``key``.

    ``cache_dir=None`` always computes. A damaged entry is computed again."""
    if cache_dir is None:
        return compute()
    text = json.dumps(key, sort_keys=True)
    path = Path(cache_dir) / f"{hashlib.sha256(text.encode('utf-8')).hexdigest()}.json"
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
        if entry["key"] == key:
            print(json.dumps({"cached_scores": str(path)}), flush=True)
            return entry["scores"]
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass
    scores = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.tmp")
    partial.write_text(json.dumps({"key": key, "scores": scores}) + "\n", encoding="utf-8")
    os.replace(partial, path)
    return scores


@torch.inference_mode()
def score_checkpoint(ckpt: Path, rows: list[dict], device: str, utmos_model, asr, cache_dir: Path | None = None) -> dict:
    """Per-utterance scores of a ``.pt`` checkpoint."""
    def compute():
        model = load_model(ckpt, device, check_frontend=False)

        def speak(text, voice):
            return speak_text(model, text, voice=voice, peak=None)[0].detach().float().cpu()
        return score_rows(speak, rows, device, utmos_model, asr, {"ckpt": str(ckpt)})

    return cached(cache_dir, score_key("pytorch", ckpt, rows, device, utmos_model is not None, asr is not None), compute)


@torch.inference_mode()
def score_onnx(onnx_path: Path, rows: list[dict], device: str, utmos_model, asr, threads: int = 4, cache_dir: Path | None = None) -> dict:
    """Per-utterance scores of an exported ONNX file, run on the CPU."""
    def compute():
        sess = ort_session(onnx_path, threads)

        def speak(text, voice):
            audio, _ = sess.run(None, onnx_feeds(text, voice))
            return torch.from_numpy(np.asarray(audio).reshape(-1).astype(np.float32))
        return score_rows(speak, rows, device, utmos_model, asr, {"onnx": str(onnx_path)})

    return cached(cache_dir, score_key("onnx", onnx_path, rows, device, utmos_model is not None, asr is not None, threads), compute)
