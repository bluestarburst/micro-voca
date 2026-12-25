"""Pre-Phase-3 gate: test_200 UTMOS/WER + PyTorch/ONNX CPU ×RT for distill vs baseline."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .export import export, example_inputs
from .infer import load_model, speak_text
from .text import set_frontend


def bootstrap_ci(values, n=2000, alpha=0.05, seed=0):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return float("nan"), (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(values.mean()), (float(lo), float(hi))


def load_utmos(device):
    return torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()


def score_utmos(model, wave: torch.Tensor, device: str) -> float:
    import torchaudio

    audio = wave.unsqueeze(0).to(device)
    audio = torchaudio.functional.resample(audio, 24000, 16000)
    return float(model(audio, 16000).item())


def whisper_wer(asr, text: str, wave: np.ndarray) -> float | None:
    if asr is None:
        return None
    import re

    import librosa
    from jiwer import wer

    audio = wave.astype(np.float32)
    audio = librosa.resample(audio, orig_sr=24000, target_sr=16000)
    segments, _ = asr.transcribe(audio, language="en", beam_size=1)
    hyp = " ".join(s.text for s in segments).strip().lower()
    ref = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", text.lower())).strip()
    hyp = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", hyp)).strip()
    if not ref:
        return None
    return float(wer(ref, hyp)) * 100.0


def export_pair(ckpt: Path, out_dir: Path, stem: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(ckpt, "cpu", check_frontend=False)
    params = sum(p.numel() for p in model.parameters())
    fp32 = out_dir / f"{stem}.onnx"
    int8 = out_dir / f"{stem}.int8.onnx"
    if not fp32.exists():
        export(model, fp32, optimized=False)
    if not int8.exists():
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    return {
        "params": params,
        "params_m": params / 1e6,
        "pt_mb": ckpt.stat().st_size / 1e6,
        "onnx_fp32_mb": fp32.stat().st_size / 1e6,
        "onnx_int8_mb": int8.stat().st_size / 1e6,
        "onnx_fp32": str(fp32),
        "onnx_int8": str(int8),
    }


@torch.inference_mode()
def eval_pytorch(ckpt: Path, rows: list[dict], device: str, utmos_model, asr) -> dict:
    model = load_model(ckpt, device, check_frontend=False)
    per = {"F2": {"utmos": [], "wer": []}, "M2": {"utmos": [], "wer": []}}
    for i, row in enumerate(rows):
        voice = row["voice"]
        wave, _ = speak_text(model, row["text"], voice=voice, peak=None)
        wave = wave.detach().float().cpu()
        if utmos_model is not None:
            per[voice]["utmos"].append(score_utmos(utmos_model, wave, device))
        if asr is not None:
            w = whisper_wer(asr, row["text"], wave.numpy())
            if w is not None:
                per[voice]["wer"].append(w)
        if (i + 1) % 25 == 0:
            print(json.dumps({"ckpt": str(ckpt), "progress": i + 1, "total": len(rows)}), flush=True)
    out = {}
    for voice in ("F2", "M2"):
        mean, ci = bootstrap_ci(per[voice]["utmos"])
        out[f"utmos_{voice.lower()}"] = {"mean": mean, "ci95": ci, "n": len(per[voice]["utmos"])}
        wers = per[voice]["wer"]
        out[f"wer_{voice.lower()}"] = float(np.mean(wers)) if wers else float("nan")
        out[f"n_wer_{voice.lower()}"] = len(wers)
    f2, m2 = out["utmos_f2"]["mean"], out["utmos_m2"]["mean"]
    out["utmos_mean"] = 0.5 * (f2 + m2) if f2 == f2 and m2 == m2 else float("nan")
    return out


def pytorch_xrt(ckpt: Path, rows: list[dict], threads: int, warmup: int = 3, limit: int = 20) -> dict:
    torch.set_num_threads(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    model = load_model(ckpt, "cpu", check_frontend=False)
    xs = []
    n = 0
    for row in rows:
        t0 = time.perf_counter()
        wave, _ = speak_text(model, row["text"], voice=row["voice"], peak=None)
        elapsed = time.perf_counter() - t0
        audio_sec = float(wave.numel()) / 24000.0
        if n >= warmup:
            xs.append(audio_sec / max(elapsed, 1e-9))
        n += 1
        if len(xs) >= limit:
            break
    return {"x_realtime_median": float(np.median(xs)), "x_realtime_mean": float(np.mean(xs)), "n": len(xs), "threads": threads}


def _ort_session(path: Path, threads: int):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def onnx_xrt(onnx_path: Path, rows: list[dict], threads: int, warmup: int = 3, limit: int = 20) -> dict:
    from .text import phonemize

    sess = _ort_session(onnx_path, threads)
    xs = []
    n = 0
    for row in rows:
        phones = phonemize(row["text"])
        tokens = np.asarray([phones.ids], dtype=np.int64)
        stress = np.asarray([phones.stress], dtype=np.int64)
        voice = np.asarray([0 if row["voice"] == "F2" else 1], dtype=np.int64)
        feeds = {
            "tokens": tokens,
            "stress": stress,
            "voice": voice,
            "speed": np.asarray([1.0], dtype=np.float32),
            "pitch_shift": np.asarray([0.0], dtype=np.float32),
            "pitch_range": np.asarray([1.0], dtype=np.float32),
        }
        t0 = time.perf_counter()
        audio, _dur = sess.run(None, feeds)
        elapsed = time.perf_counter() - t0
        audio_sec = float(np.asarray(audio).size) / 24000.0
        if n >= warmup:
            xs.append(audio_sec / max(elapsed, 1e-9))
        n += 1
        if len(xs) >= limit:
            break
    return {"x_realtime_median": float(np.median(xs)), "x_realtime_mean": float(np.mean(xs)), "n": len(xs), "threads": threads}


def ear_sanity(ab_dir: Path) -> list[dict]:
    """Objective pair checks (duration / trailing silence / peak) for human ear triage."""
    index = json.loads((ab_dir / "index.json").read_text(encoding="utf-8"))
    reports = []
    for item in index:
        b, c = Path(item["baseline"]), Path(item["convnext"])
        bw, sr = sf.read(str(b))
        cw, _ = sf.read(str(c))
        def trail_ms(w):
            thr = 0.01 * (np.max(np.abs(w)) + 1e-8)
            idx = np.where(np.abs(w) > thr)[0]
            if idx.size == 0:
                return float("nan")
            return 1000.0 * (len(w) - 1 - idx[-1]) / sr
        reports.append({
            "voice": item["voice"],
            "text": item["text"][:80],
            "dur_b": len(bw) / sr,
            "dur_c": len(cw) / sr,
            "dur_ratio": (len(cw) / sr) / max(len(bw) / sr, 1e-9),
            "peak_b": float(np.max(np.abs(bw))),
            "peak_c": float(np.max(np.abs(cw))),
            "trail_ms_b": trail_ms(bw),
            "trail_ms_c": trail_ms(cw),
        })
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("weights/tiny-voca.pt"))
    parser.add_argument("--student", type=Path, default=Path("runs/convnext_distill_104k/best_utmos.pt"))
    parser.add_argument("--eval-set", type=Path, default=Path("eval_sets/test_200.jsonl"))
    parser.add_argument("--onnx-dir", type=Path, default=Path("runs/phase2_onnx"))
    parser.add_argument("--ab-dir", type=Path, default=Path("../outputs/ConvNeXt-Voca/ab_phase2"))
    parser.add_argument("--output", type=Path, default=Path("../outputs/ConvNeXt-Voca/PHASE2_TEST200.md"))
    parser.add_argument("--json-out", type=Path, default=Path("../outputs/ConvNeXt-Voca/PHASE2_TEST200.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frontend", default="own")
    parser.add_argument("--no-asr", action="store_true")
    parser.add_argument("--rtf-limit", type=int, default=24)
    args = parser.parse_args()

    set_frontend(args.frontend)
    rows = [json.loads(l) for l in args.eval_set.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = sorted(rows, key=lambda r: (r["voice"], r["id"]))

    print(json.dumps({"exporting": True}), flush=True)
    sizes = {
        "baseline": export_pair(args.baseline, args.onnx_dir, "baseline"),
        "convnext_distill": export_pair(args.student, args.onnx_dir, "convnext_distill"),
    }

    utmos = load_utmos(args.device)
    asr = None
    if not args.no_asr:
        try:
            from faster_whisper import WhisperModel

            asr = WhisperModel("small.en", device="cpu", compute_type="int8")
        except Exception as exc:
            print(json.dumps({"asr_unavailable": str(exc)}), flush=True)

    print(json.dumps({"eval_baseline": True, "n": len(rows)}), flush=True)
    base_eval = eval_pytorch(args.baseline, rows, args.device, utmos, asr)
    print(json.dumps({"eval_student": True}), flush=True)
    stud_eval = eval_pytorch(args.student, rows, args.device, utmos, asr)

    # CPU benches on a short balanced subset (first 12 F2 + 12 M2 from test_200).
    bench_rows = [r for r in rows if r["voice"] == "F2"][:12] + [r for r in rows if r["voice"] == "M2"][:12]
    cpu = {"pytorch": {}, "onnx_fp32": {}, "onnx_int8": {}}
    for threads in (1, 4):
        print(json.dumps({"bench": "pytorch", "threads": threads}), flush=True)
        cpu["pytorch"][f"{threads}t_baseline"] = pytorch_xrt(args.baseline, bench_rows, threads, limit=args.rtf_limit)
        cpu["pytorch"][f"{threads}t_student"] = pytorch_xrt(args.student, bench_rows, threads, limit=args.rtf_limit)
        print(json.dumps({"bench": "onnx_fp32", "threads": threads}), flush=True)
        cpu["onnx_fp32"][f"{threads}t_baseline"] = onnx_xrt(Path(sizes["baseline"]["onnx_fp32"]), bench_rows, threads, limit=args.rtf_limit)
        cpu["onnx_fp32"][f"{threads}t_student"] = onnx_xrt(Path(sizes["convnext_distill"]["onnx_fp32"]), bench_rows, threads, limit=args.rtf_limit)
        print(json.dumps({"bench": "onnx_int8", "threads": threads}), flush=True)
        cpu["onnx_int8"][f"{threads}t_baseline"] = onnx_xrt(Path(sizes["baseline"]["onnx_int8"]), bench_rows, threads, limit=args.rtf_limit)
        cpu["onnx_int8"][f"{threads}t_student"] = onnx_xrt(Path(sizes["convnext_distill"]["onnx_int8"]), bench_rows, threads, limit=args.rtf_limit)

    ear = ear_sanity(args.ab_dir) if (args.ab_dir / "index.json").exists() else []

    wer_f2_delta = stud_eval["wer_f2"] - base_eval["wer_f2"]
    wer_m2_delta = stud_eval["wer_m2"] - base_eval["wer_m2"]
    ort_1t_base = cpu["onnx_fp32"]["1t_baseline"]["x_realtime_median"]
    ort_1t_stud = cpu["onnx_fp32"]["1t_student"]["x_realtime_median"]
    ort_int8_1t_base = cpu["onnx_int8"]["1t_baseline"]["x_realtime_median"]
    ort_int8_1t_stud = cpu["onnx_int8"]["1t_student"]["x_realtime_median"]

    stop_wer = (wer_f2_delta > 0.5) or (wer_m2_delta > 0.5)
    stop_speed = (ort_1t_stud < ort_1t_base) and (ort_int8_1t_stud < ort_int8_1t_base)
    gate = "STOP" if (stop_wer or stop_speed) else "GO"
    reasons = []
    if stop_wer:
        reasons.append(f"WER worsened >0.5 pts (F2 Δ={wer_f2_delta:+.2f}, M2 Δ={wer_m2_delta:+.2f})")
    if stop_speed:
        reasons.append("ONNX CPU ×RT slower than baseline on both FP32 and INT8 (1t)")
    if not reasons:
        reasons.append("WER within 0.5 pts and ONNX ×RT not slower than baseline on both FP32+INT8")

    payload = {
        "cpu_model": platform.processor() or platform.machine(),
        "sizes": sizes,
        "baseline_eval": base_eval,
        "student_eval": stud_eval,
        "cpu": cpu,
        "ear_sanity": ear,
        "gate": gate,
        "reasons": reasons,
        "deltas": {
            "wer_f2": wer_f2_delta,
            "wer_m2": wer_m2_delta,
            "utmos_mean": stud_eval["utmos_mean"] - base_eval["utmos_mean"],
            "ort_fp32_1t_speedup": ort_1t_stud / max(ort_1t_base, 1e-9),
            "ort_int8_1t_speedup": ort_int8_1t_stud / max(ort_int8_1t_base, 1e-9),
        },
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def fmt_ci(block):
        m, (lo, hi) = block["mean"], block["ci95"]
        return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"

    lines = [
        "# Phase 2 pre-Phase-3 gate — `test_200`",
        "",
        f"**Gate: {gate}** — {'; '.join(reasons)}",
        "",
        f"- Baseline: `{args.baseline}`",
        f"- Student: `{args.student}` (`best_utmos.pt`)",
        f"- CPU: `{payload['cpu_model']}`",
        "",
        "## Size",
        "",
        "| System | Params | `.pt` MB | ONNX FP32 MB | ONNX INT8 MB |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Baseline | {sizes['baseline']['params']:,} | {sizes['baseline']['pt_mb']:.2f} | {sizes['baseline']['onnx_fp32_mb']:.2f} | {sizes['baseline']['onnx_int8_mb']:.2f} |",
        f"| ConvNeXt+Distill | {sizes['convnext_distill']['params']:,} | {sizes['convnext_distill']['pt_mb']:.2f} | {sizes['convnext_distill']['onnx_fp32_mb']:.2f} | {sizes['convnext_distill']['onnx_int8_mb']:.2f} |",
        "",
        "## `test_200` UTMOS (95% bootstrap CI) + Whisper WER %",
        "",
        "| System | UTMOS F2 | UTMOS M2 | UTMOS mean | WER F2 | WER M2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Baseline | {fmt_ci(base_eval['utmos_f2'])} | {fmt_ci(base_eval['utmos_m2'])} | {base_eval['utmos_mean']:.3f} | {base_eval['wer_f2']:.2f} | {base_eval['wer_m2']:.2f} |",
        f"| ConvNeXt+Distill | {fmt_ci(stud_eval['utmos_f2'])} | {fmt_ci(stud_eval['utmos_m2'])} | {stud_eval['utmos_mean']:.3f} | {stud_eval['wer_f2']:.2f} | {stud_eval['wer_m2']:.2f} |",
        f"| Δ (student−base) | | | {payload['deltas']['utmos_mean']:+.3f} | {wer_f2_delta:+.2f} | {wer_m2_delta:+.2f} |",
        "",
        "## CPU ×RT (median; higher is faster)",
        "",
        "| Backend | Threads | Baseline | ConvNeXt+Distill | Speedup |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for backend in ("pytorch", "onnx_fp32", "onnx_int8"):
        for threads in (1, 4):
            b = cpu[backend][f"{threads}t_baseline"]["x_realtime_median"]
            s = cpu[backend][f"{threads}t_student"]["x_realtime_median"]
            lines.append(f"| {backend} | {threads} | {b:.2f}× | {s:.2f}× | {s/max(b,1e-9):.2f}× |")

    lines += [
        "",
        "## A/B ear-sanity (objective)",
        "",
        "| Voice | dur_ratio (ours/base) | trail_ms base | trail_ms ours | peak ours |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for e in ear:
        lines.append(
            f"| {e['voice']} | {e['dur_ratio']:.3f} | {e['trail_ms_b']:.0f} | {e['trail_ms_c']:.0f} | {e['peak_c']:.3f} |"
        )
    lines += [
        "",
        "Listen manually: `outputs/ConvNeXt-Voca/ab_phase2/` (5 F2 + 5 M2 pairs).",
        "",
        f"JSON: `{args.json_out}`",
    ]
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(args.output), "gate": gate, "deltas": payload["deltas"]}), flush=True)


if __name__ == "__main__":
    main()
