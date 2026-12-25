"""Locked evaluation: DSP / zero-shot Vocos / fine-tuned Vocos (+ optional INT8).

Writes:
  - per-system WAVs under out_dir/{baseline,zeroshot,finetuned}/
  - metrics.json (legacy summary)
  - eval_results.json (schema consumed by make_figures.py)
  - samples/{gt,dsp,zeroshot,ours}.wav for one spectrogram utterance when GT available
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from vocos import Vocos

from .audio_index import build_index, discover_parquet, load_wave
from .infer import limit_peak, load_model, match_frontend, speak_text
from .text import set_frontend


def load_vocos(pretrained: str, checkpoint: Path | None, device: str) -> Vocos:
    vocos = Vocos.from_pretrained(pretrained).to(device).eval()
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        vocos.load_state_dict(state["state_dict"])
    for p in vocos.parameters():
        p.requires_grad_(False)
    return vocos


@torch.inference_mode()
def synthesize(tts, text: str, voice: str, vocos: Vocos | None, device: str) -> torch.Tensor:
    wave, _ = speak_text(tts, text, voice=voice, peak=None)
    wave = wave.to(device)
    if vocos is not None:
        wav_t = wave.unsqueeze(0)
        mel = vocos.feature_extractor(wav_t)
        wave = vocos.decode(mel).squeeze(0).float().cpu()
    else:
        wave = wave.float().cpu()
    return limit_peak(wave)


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "ci95": [None, None]}
    means = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(n_boot)]
    return {"mean": float(arr.mean()), "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]}


def load_utmos(device: str):
    try:
        return torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()
    except Exception as exc:
        print(f"UTMOS unavailable: {exc}")
        return None


@torch.inference_mode()
def score_utmos(model, wave: torch.Tensor, sr: int, device: str) -> float | None:
    if model is None:
        return None
    import torchaudio

    audio = wave.unsqueeze(0).to(device)
    if sr != 16000:
        audio = torchaudio.functional.resample(audio, sr, 16000)
    return float(model(audio, 16000).item())


def whisper_wer(asr, text: str, wave: np.ndarray, sr: int) -> float | None:
    if asr is None:
        return None
    import re

    import librosa
    from jiwer import wer

    audio = wave.astype(np.float32)
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    segments, _ = asr.transcribe(audio, language="en", beam_size=1)
    hyp = " ".join(s.text for s in segments).strip().lower()
    ref = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", text.lower())).strip()
    hyp = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", hyp)).strip()
    if not ref:
        return None
    return float(wer(ref, hyp)) * 100.0  # percent for figures


def count_params_m(module) -> float:
    if module is None:
        return 0.0
    return sum(p.numel() for p in module.parameters()) / 1e6


def median_rtf(tts_ckpt: Path, sentences: list[dict], voice: str, vocos_loader, threads: int, warmup: int = 2):
    torch.set_num_threads(threads)
    tts = load_model(tts_ckpt, "cpu")
    vocos = vocos_loader() if vocos_loader else None
    rtfs = []
    i = 0
    for row in sentences:
        if row["voice"] != voice:
            continue
        t0 = time.perf_counter()
        _ = synthesize(tts, row["text"], voice, vocos, "cpu")
        elapsed = time.perf_counter() - t0
        # approximate duration from text length is weak; re-synth once for length
        wave = synthesize(tts, row["text"], voice, vocos, "cpu")
        audio_sec = wave.numel() / 24000.0
        if i >= warmup:
            rtfs.append(elapsed / max(audio_sec, 1e-6))
        i += 1
    if not rtfs:
        return None
    med = float(np.median(rtfs))
    return {"median_rtf": med, "x_realtime": 1.0 / med, "n": len(rtfs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="tiny-voca.pt")
    parser.add_argument("--eval-set", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--vocos-pretrained", default="charactr/vocos-mel-24khz")
    parser.add_argument("--vocos-finetuned", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--systems", nargs="+", default=["baseline", "zeroshot", "finetuned"])
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--no-asr", action="store_true")
    parser.add_argument("--no-utmos", action="store_true")
    parser.add_argument("--rtf-voices", nargs="+", default=["F2"])
    parser.add_argument("--demo-pairs", type=int, default=20)
    parser.add_argument("--parquet-roots", type=Path, nargs="*", default=[])
    parser.add_argument("--audio-index", type=Path, default=Path("data/audio_index.json"))
    parser.add_argument("--cpu-model", default=platform.processor() or platform.machine())
    args = parser.parse_args()

    set_frontend("own")
    match_frontend(args.checkpoint)
    tts = load_model(args.checkpoint, args.device)
    rows = [json.loads(l) for l in args.eval_set.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Stable order for paired deltas
    rows = sorted(rows, key=lambda r: (r["voice"], r["id"]))
    if args.max_items:
        rows = rows[: args.max_items]

    system_map = {}
    if "baseline" in args.systems:
        system_map["baseline"] = None
    if "zeroshot" in args.systems:
        system_map["zeroshot"] = load_vocos(args.vocos_pretrained, None, args.device)
    if "finetuned" in args.systems:
        if args.vocos_finetuned is None:
            raise SystemExit("--vocos-finetuned required for finetuned system")
        system_map["finetuned"] = load_vocos(args.vocos_pretrained, args.vocos_finetuned, args.device)

    utmos = None if args.no_utmos else load_utmos(args.device)
    asr = None
    if not args.no_asr:
        try:
            from faster_whisper import WhisperModel

            # Prefer CPU for ASR: faster-whisper CUDA needs a matching cuBLAS
            # that is often missing next to the PyTorch CUDA wheel.
            asr = WhisperModel("small.en", device="cpu", compute_type="int8")
        except Exception as exc:
            print(f"ASR unavailable: {exc}")

    gt_index = None
    if args.parquet_roots:
        files = discover_parquet(args.parquet_roots)
        gt_index = build_index(files, args.audio_index)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {}
    per_utt = {name: {"F2": [], "M2": [], "wer_f2": [], "wer_m2": [], "ids_f2": [], "ids_m2": []} for name in system_map}

    for name, vocos in system_map.items():
        out = args.out_dir / name
        out.mkdir(parents=True, exist_ok=True)
        demos = []
        for i, row in enumerate(rows):
            wave = synthesize(tts, row["text"], row["voice"], vocos, args.device)
            path = out / f"{row['id']}.wav"
            sf.write(path, wave.numpy(), 24000, subtype="FLOAT")
            u = score_utmos(utmos, wave, 24000, args.device)
            w = whisper_wer(asr, row["text"], wave.numpy(), 24000)
            voice = row["voice"]
            if u is not None:
                per_utt[name][voice].append(u)
                per_utt[name][f"ids_{voice.lower()}"].append(row["id"])
            if w is not None:
                per_utt[name][f"wer_{voice.lower()}"].append(w)
            if len(demos) < args.demo_pairs:
                demos.append({"id": row["id"], "voice": voice, "text": row["text"], "path": str(path)})
            if (i + 1) % 20 == 0:
                print(f"{name}: {i+1}/{len(rows)}", flush=True)
        (out / "demos.json").write_text(json.dumps(demos, indent=2), encoding="utf-8")
        metrics[name] = {
            voice: {
                "utmos": bootstrap_ci(per_utt[name][voice]),
                "wer": bootstrap_ci(per_utt[name][f"wer_{voice.lower()}"]),
                "n_utmos": len(per_utt[name][voice]),
                "n_wer": len(per_utt[name][f"wer_{voice.lower()}"]),
            }
            for voice in ("F2", "M2")
        }

    # CPU RTF
    rtf_rows = [r for r in rows if r["voice"] in args.rtf_voices][:12]
    metrics["rtf_pytorch"] = {}
    rtf_x4 = {}
    rtf_x1 = {}
    for name in system_map:

        def loader(n=name):
            if n == "baseline":
                return None
            ckpt = args.vocos_finetuned if n == "finetuned" else None
            return load_vocos(args.vocos_pretrained, ckpt, "cpu")

        metrics["rtf_pytorch"][name] = {}
        for threads in (1, 4):
            for voice in args.rtf_voices:
                key = f"{voice}_t{threads}"
                result = median_rtf(args.checkpoint, rtf_rows, voice, loader, threads)
                metrics["rtf_pytorch"][name][key] = result
                if result and voice == args.rtf_voices[0]:
                    if threads == 4:
                        rtf_x4[name] = result["x_realtime"]
                    else:
                        rtf_x1[name] = result["x_realtime"]

    # Spec samples: pick first F2 with GT if possible
    sample_row = next((r for r in rows if r["voice"] == "F2"), rows[0] if rows else None)
    samples_dir = args.out_dir / "samples"
    samples_dir.mkdir(exist_ok=True)
    if sample_row is not None:
        if "baseline" in system_map:
            shutil_copy = args.out_dir / "baseline" / f"{sample_row['id']}.wav"
            if shutil_copy.exists():
                import shutil

                shutil.copy2(shutil_copy, samples_dir / "dsp.wav")
        if "zeroshot" in system_map:
            p = args.out_dir / "zeroshot" / f"{sample_row['id']}.wav"
            if p.exists():
                import shutil

                shutil.copy2(p, samples_dir / "zeroshot.wav")
        if "finetuned" in system_map:
            p = args.out_dir / "finetuned" / f"{sample_row['id']}.wav"
            if p.exists():
                import shutil

                shutil.copy2(p, samples_dir / "ours.wav")
        if gt_index is not None and sample_row["id"] in gt_index:
            try:
                gt = load_wave(gt_index, sample_row["id"], 24000)
                sf.write(samples_dir / "gt.wav", gt.numpy(), 24000, subtype="FLOAT")
            except Exception as exc:
                print(f"GT sample skip: {exc}")
        (samples_dir / "sample_meta.json").write_text(json.dumps(sample_row, indent=2), encoding="utf-8")

    # eval_results.json for make_figures.py
    tts_params = 4.537291
    vocos_params = count_params_m(system_map.get("zeroshot") or system_map.get("finetuned"))
    disk_tts = args.checkpoint.stat().st_size / (1024 * 1024) if args.checkpoint.exists() else 18.2

    def mean_or(vals, default=0.0):
        return float(np.mean(vals)) if vals else default

    label_map = {
        "baseline": ("baseline_dsp", "tiny-voca (DSP)", tts_params, disk_tts),
        "zeroshot": ("zeroshot_vocos", "+ Zero-Shot Vocos", tts_params + vocos_params, disk_tts + 54.0),
        "finetuned": ("finetuned_vocos_fp32", "+ Fine-Tuned Vocos (FP32)", tts_params + vocos_params, disk_tts + 54.0),
    }
    systems_out = {}
    for name in system_map:
        key, label, params_m, disk_mb = label_map[name]
        systems_out[key] = {
            "label": label,
            "params_m": round(params_m, 3),
            "disk_mb": round(disk_mb, 2),
            "x_realtime_1t": float(rtf_x1.get(name) or 0.0),
            "x_realtime_4t": float(rtf_x4.get(name) or 0.0),
            "wer_f2": mean_or(per_utt[name]["wer_f2"]),
            "wer_m2": mean_or(per_utt[name]["wer_m2"]),
            "utmos_f2": per_utt[name]["F2"],
            "utmos_m2": per_utt[name]["M2"],
            "ids_f2": per_utt[name]["ids_f2"],
            "ids_m2": per_utt[name]["ids_m2"],
        }

    n_f2 = sum(1 for r in rows if r["voice"] == "F2")
    n_m2 = sum(1 for r in rows if r["voice"] == "M2")
    eval_results = {
        "meta": {
            "cpu_model": args.cpu_model,
            "num_threads": 4,
            "runtime": "pytorch",
            "test_utterances_per_voice": min(n_f2, n_m2) if n_f2 and n_m2 else max(n_f2, n_m2),
            "eval_set": str(args.eval_set),
        },
        "systems": systems_out,
    }
    (args.out_dir / "eval_results.json").write_text(json.dumps(eval_results, indent=2), encoding="utf-8")
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"wrote {args.out_dir / 'eval_results.json'}")


if __name__ == "__main__":
    main()
