"""15-minute read-only diagnostic for the Vocos FT crater.

Prints the five checks:
  1. UTMOS of gt_wav (full utterances, val pairs)
  2. UTMOS of dsp_wav (full utterances, val pairs)
  3. UTMOS of unmodified pretrained Vocos(dsp_wav)  [= step-0 pair domain]
  4. RMS ratio pair_dsp vs free-run baseline + lag dsp vs gt
  5. Paths for ear check (ab_demo)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from vocos import Vocos

ROOT = Path(__file__).resolve().parents[1]
VAL_PAIRS = ROOT / "data" / "vocoder_pairs" / "validation" / "pairs.jsonl"
EVAL_BASE = ROOT / "eval_out" / "test_200" / "baseline"
N_UTMOS = 40  # 20 F2 + 20 M2 if available
N_RMS = 50
MAX_LAG = 512
SR = 24000


def lag_samples(a: np.ndarray, b: np.ndarray, max_lag: int = MAX_LAG) -> int:
    a = a - a.mean()
    b = b - b.mean()
    n = min(len(a), len(b), SR * 4)
    a, b = a[:n], b[:n]
    corr = np.correlate(a, b, mode="full")
    mid = len(a) - 1
    window = corr[mid - max_lag : mid + max_lag + 1]
    return int(window.argmax() - max_lag)


def score_utmos(model, wave: np.ndarray, device: str) -> float:
    audio = torch.from_numpy(wave.astype(np.float32)).unsqueeze(0).to(device)
    if audio.shape[-1] < 400:  # too short
        return float("nan")
    audio16 = torchaudio.functional.resample(audio, SR, 16000)
    with torch.inference_mode():
        return float(model(audio16, 16000).item())


def load_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def pick_balanced(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    by = {"F2": [r for r in rows if r.get("voice") == "F2"], "M2": [r for r in rows if r.get("voice") == "M2"]}
    per = max(1, n // 2)
    out = []
    for v in ("F2", "M2"):
        pool = by[v]
        out.extend(pool if len(pool) <= per else rng.sample(pool, per))
    return out


def mean_ci(xs: list[float]) -> dict:
    arr = np.asarray([x for x in xs if np.isfinite(x)], dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "mean": float("nan")}
    return {"n": int(len(arr)), "mean": float(arr.mean()), "std": float(arr.std())}


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_rows(VAL_PAIRS)
    sample = pick_balanced(rows, N_UTMOS)
    print(f"device={device} val_pairs={len(rows)} utmos_sample={len(sample)}", flush=True)

    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device).eval()

    gt_scores: dict[str, list[float]] = {"F2": [], "M2": []}
    dsp_scores: dict[str, list[float]] = {"F2": [], "M2": []}
    zs_scores: dict[str, list[float]] = {"F2": [], "M2": []}
    lags: list[int] = []
    rms_pair: list[float] = []
    durations: list[float] = []

    for i, row in enumerate(sample):
        voice = row["voice"]
        dsp, sr1 = sf.read(row["dsp_wav"], dtype="float32")
        gt, sr2 = sf.read(row["gt_wav"], dtype="float32")
        assert sr1 == sr2 == SR
        durations.append(len(dsp) / SR)
        lags.append(lag_samples(dsp, gt))
        rms_pair.append(float(np.sqrt(np.mean(dsp**2)) + 1e-12))

        gt_scores[voice].append(score_utmos(utmos, gt, device))
        dsp_scores[voice].append(score_utmos(utmos, dsp, device))

        with torch.inference_mode():
            t = torch.from_numpy(dsp).unsqueeze(0).to(device)
            pred = vocos.decode(vocos.feature_extractor(t)).float().squeeze(0).cpu().numpy()
        zs_scores[voice].append(score_utmos(utmos, pred, device))
        if (i + 1) % 10 == 0:
            print(f"  utmos progress {i+1}/{len(sample)}", flush=True)

    # Also score with the SAME crop the trainer used (first 4s) for zeroshot
    crop_scores: dict[str, list[float]] = {"F2": [], "M2": []}
    for row in sample:
        voice = row["voice"]
        dsp, _ = sf.read(row["dsp_wav"], dtype="float32")
        dsp4 = dsp[: SR * 4]
        with torch.inference_mode():
            t = torch.from_numpy(dsp4).unsqueeze(0).to(device)
            pred = vocos.decode(vocos.feature_extractor(t)).float().squeeze(0).cpu().numpy()
        crop_scores[voice].append(score_utmos(utmos, pred, device))

    # RMS: pair dsp vs free-run baseline WAVs (match by id stem when possible)
    free_rms: list[float] = []
    pair_rms_matched: list[float] = []
    ratios: list[float] = []
    if EVAL_BASE.exists():
        base_map = {p.stem: p for p in EVAL_BASE.glob("*.wav")}
        rng = random.Random(0)
        candidates = [r for r in rows if Path(r["dsp_wav"]).stem in base_map]
        take = candidates if len(candidates) <= N_RMS else rng.sample(candidates, N_RMS)
        for row in take:
            stem = Path(row["dsp_wav"]).stem
            pair, _ = sf.read(row["dsp_wav"], dtype="float32")
            free, _ = sf.read(base_map[stem], dtype="float32")
            rp = float(np.sqrt(np.mean(pair**2)) + 1e-12)
            rf = float(np.sqrt(np.mean(free**2)) + 1e-12)
            pair_rms_matched.append(rp)
            free_rms.append(rf)
            ratios.append(rp / rf)
        print(f"rms matched stems={len(take)}", flush=True)
    else:
        print("WARN: no eval_out/test_200/baseline for free-run RMS", flush=True)

    def pack(d: dict[str, list[float]]) -> dict:
        return {
            "F2": mean_ci(d["F2"]),
            "M2": mean_ci(d["M2"]),
            "mean": mean_ci(d["F2"] + d["M2"]),
        }

    report = {
        "check1_gt_utmos_full": pack(gt_scores),
        "check2_dsp_utmos_full": pack(dsp_scores),
        "check3_step0_zeroshot_vocos_on_pair_dsp_full": pack(zs_scores),
        "check3b_step0_zeroshot_on_pair_dsp_first4s_crop": pack(crop_scores),
        "check4_lag_samples": {
            "n": len(lags),
            "median": int(np.median(lags)),
            "mean": float(np.mean(lags)),
            "max_abs": int(np.max(np.abs(lags))),
            "pct_abs_gt_128": float(np.mean(np.abs(lags) > 128) * 100),
            "pct_abs_gt_256": float(np.mean(np.abs(lags) > 256) * 100),
        },
        "check4_rms": {
            "pair_dsp_mean": float(np.mean(rms_pair)) if rms_pair else None,
            "matched_n": len(ratios),
            "ratio_pair_over_freerun_mean": float(np.mean(ratios)) if ratios else None,
            "ratio_median": float(np.median(ratios)) if ratios else None,
            "ratio_p10_p90": [float(np.percentile(ratios, 10)), float(np.percentile(ratios, 90))] if ratios else None,
        },
        "pair_dsp_duration_sec": {
            "mean": float(np.mean(durations)),
            "median": float(np.median(durations)),
            "min": float(np.min(durations)),
            "max": float(np.max(durations)),
        },
        "training_note": {
            "first_val_logged_at_step": 5000,
            "gan_start_step": 5000,
            "first_val_utmos_mean": 2.673,
            "step0_never_logged": True,
            "interpretation_hint": (
                "If check3 ~4.1 then Suspect1 (mel-only warmup) is primary; "
                "if check3 ~2.7 then Suspect2 (pair/crop/scale) is primary."
            ),
        },
        "ear_check_paths": {
            "ab_demo": str(ROOT / "paper" / "ab_demo" / "index.html"),
            "sample_baseline": str(ROOT / "paper" / "ab_demo" / "audio" / "baseline_0ad2461702d9e28b_F2.wav"),
            "sample_zeroshot": str(ROOT / "paper" / "ab_demo" / "audio" / "zeroshot_0ad2461702d9e28b_F2.wav"),
            "sample_finetuned": str(ROOT / "paper" / "ab_demo" / "audio" / "finetuned_0ad2461702d9e28b_F2.wav"),
        },
    }

    out = ROOT / "eval_out" / "diagnostics" / "vocos_failure_15min.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
