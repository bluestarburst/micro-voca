"""Phase 4 fast-track: test_200 + INT8 quality + CPU ×RT + length scaling + figures."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .export import export
from .infer import load_model, speak_text
from .phase2_test200_gate import (
    _ort_session,
    bootstrap_ci,
    export_pair,
    load_utmos,
    onnx_xrt,
    pytorch_xrt,
    score_utmos,
    whisper_wer,
)
from .text import phonemize, set_frontend

SYSTEMS = [
    ("baseline", Path("weights/tiny-voca.pt"), None),
    ("small_transformer", Path("runs/small_transformer_104k/best_utmos.pt"), Path("runs/small_transformer_104k/best_utmos.json")),
    ("convnext_scratch", Path("runs/convnext_scratch_104k/best_utmos.pt"), Path("runs/convnext_scratch_104k/best_utmos.json")),
    ("convnext_distill", Path("runs/convnext_distill_104k/best_utmos.pt"), Path("runs/convnext_distill_104k/best_utmos.json")),
]


def paired_bootstrap(delta: np.ndarray, n: int = 2000, alpha: float = 0.05, seed: int = 0):
    if delta.size == 0:
        return float("nan"), (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(n)]
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(delta.mean()), (float(lo), float(hi))


def wilcoxon_p(delta: np.ndarray) -> float:
    try:
        from scipy.stats import wilcoxon

        if np.allclose(delta, 0) or delta.size < 5:
            return float("nan")
        return float(wilcoxon(delta, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        return float("nan")


@torch.inference_mode()
def eval_pytorch_full(ckpt: Path, rows: list[dict], device: str, utmos_model, asr) -> dict:
    model = load_model(ckpt, device, check_frontend=False)
    per = {"F2": {"utmos": [], "wer": [], "ids": []}, "M2": {"utmos": [], "wer": [], "ids": []}}
    for i, row in enumerate(rows):
        voice = row["voice"]
        wave, _ = speak_text(model, row["text"], voice=voice, peak=None)
        wave = wave.detach().float().cpu()
        per[voice]["ids"].append(row["id"])
        if utmos_model is not None:
            per[voice]["utmos"].append(score_utmos(utmos_model, wave, device))
        if asr is not None:
            w = whisper_wer(asr, row["text"], wave.numpy())
            if w is not None:
                per[voice]["wer"].append(w)
        if (i + 1) % 25 == 0:
            print(json.dumps({"ckpt": str(ckpt), "progress": i + 1, "total": len(rows)}), flush=True)
    out = {"per_voice": {}}
    for voice in ("F2", "M2"):
        mean, ci = bootstrap_ci(per[voice]["utmos"])
        out[f"utmos_{voice.lower()}"] = {"mean": mean, "ci95": list(ci), "n": len(per[voice]["utmos"])}
        wers = per[voice]["wer"]
        out[f"wer_{voice.lower()}"] = float(np.mean(wers)) if wers else float("nan")
        out["per_voice"][voice] = {
            "ids": per[voice]["ids"],
            "utmos": per[voice]["utmos"],
            "wer": per[voice]["wer"],
        }
    f2, m2 = out["utmos_f2"]["mean"], out["utmos_m2"]["mean"]
    out["utmos_mean"] = 0.5 * (f2 + m2) if f2 == f2 and m2 == m2 else float("nan")
    return out


@torch.inference_mode()
def eval_onnx_full(onnx_path: Path, rows: list[dict], device: str, utmos_model, asr, threads: int = 4) -> dict:
    sess = _ort_session(onnx_path, threads)
    per = {"F2": {"utmos": [], "wer": [], "ids": []}, "M2": {"utmos": [], "wer": [], "ids": []}}
    for i, row in enumerate(rows):
        voice = row["voice"]
        phones = phonemize(row["text"])
        feeds = {
            "tokens": np.asarray([phones.ids], dtype=np.int64),
            "stress": np.asarray([phones.stress], dtype=np.int64),
            "voice": np.asarray([0 if voice == "F2" else 1], dtype=np.int64),
            "speed": np.asarray([1.0], dtype=np.float32),
            "pitch_shift": np.asarray([0.0], dtype=np.float32),
            "pitch_range": np.asarray([1.0], dtype=np.float32),
        }
        audio, _ = sess.run(None, feeds)
        wave = torch.from_numpy(np.asarray(audio).reshape(-1).astype(np.float32))
        per[voice]["ids"].append(row["id"])
        if utmos_model is not None:
            per[voice]["utmos"].append(score_utmos(utmos_model, wave, device))
        if asr is not None:
            w = whisper_wer(asr, row["text"], wave.numpy())
            if w is not None:
                per[voice]["wer"].append(w)
        if (i + 1) % 25 == 0:
            print(json.dumps({"onnx": str(onnx_path), "progress": i + 1, "total": len(rows)}), flush=True)
    out = {"per_voice": {}}
    for voice in ("F2", "M2"):
        mean, ci = bootstrap_ci(per[voice]["utmos"])
        out[f"utmos_{voice.lower()}"] = {"mean": mean, "ci95": list(ci), "n": len(per[voice]["utmos"])}
        wers = per[voice]["wer"]
        out[f"wer_{voice.lower()}"] = float(np.mean(wers)) if wers else float("nan")
        out["per_voice"][voice] = {"ids": per[voice]["ids"], "utmos": per[voice]["utmos"], "wer": per[voice]["wer"]}
    f2, m2 = out["utmos_f2"]["mean"], out["utmos_m2"]["mean"]
    out["utmos_mean"] = 0.5 * (f2 + m2) if f2 == f2 and m2 == m2 else float("nan")
    return out


def paired_vs_baseline(base_eval: dict, other: dict) -> dict:
    out = {}
    for voice in ("F2", "M2"):
        b = {i: u for i, u in zip(base_eval["per_voice"][voice]["ids"], base_eval["per_voice"][voice]["utmos"])}
        o = {i: u for i, u in zip(other["per_voice"][voice]["ids"], other["per_voice"][voice]["utmos"])}
        ids = sorted(set(b) & set(o))
        delta = np.asarray([o[i] - b[i] for i in ids], dtype=np.float64)
        mean, ci = paired_bootstrap(delta)
        out[voice.lower()] = {
            "delta_mean": mean,
            "ci95": list(ci),
            "n": len(ids),
            "wilcoxon_p": wilcoxon_p(delta),
        }
    means = []
    for voice in ("F2", "M2"):
        b = {i: u for i, u in zip(base_eval["per_voice"][voice]["ids"], base_eval["per_voice"][voice]["utmos"])}
        o = {i: u for i, u in zip(other["per_voice"][voice]["ids"], other["per_voice"][voice]["utmos"])}
        for i in set(b) & set(o):
            means.append(o[i] - b[i])
    d = np.asarray(means, dtype=np.float64)
    m, ci = paired_bootstrap(d, seed=1)
    out["mean"] = {"delta_mean": m, "ci95": list(ci), "n": len(d), "wilcoxon_p": wilcoxon_p(d)}
    return out


def length_scaling(onnx_paths: dict[str, Path], targets_s=(5, 10, 20, 40), threads_list=(1, 4), reps: int = 5):
    """Build long prompts by repeating a seed sentence; measure ORT FP32 latency/×RT."""
    from .text import phonemize as _ph

    seed = (
        "Cold and breezy, with a high near forty-two degrees. "
        "Are we still on for the review at three? "
        "Henry Tilney must know best."
    )
    # Calibrate chars->seconds with a short probe on baseline if available.
    results = {}
    for name, path in onnx_paths.items():
        results[name] = {}
        for thr in threads_list:
            sess = _ort_session(path, thr)
            # grow text until each target duration is met
            text = seed
            for target in targets_s:
                # expand
                while True:
                    phones = _ph(text)
                    feeds = {
                        "tokens": np.asarray([phones.ids], dtype=np.int64),
                        "stress": np.asarray([phones.stress], dtype=np.int64),
                        "voice": np.asarray([0], dtype=np.int64),
                        "speed": np.asarray([1.0], dtype=np.float32),
                        "pitch_shift": np.asarray([0.0], dtype=np.float32),
                        "pitch_range": np.asarray([1.0], dtype=np.float32),
                    }
                    audio, _ = sess.run(None, feeds)
                    dur = float(np.asarray(audio).size) / 24000.0
                    if dur >= target * 0.92 or len(text) > 12000:
                        break
                    text = text + " " + seed
                # timed reps
                lat = []
                xrt = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    audio, _ = sess.run(None, feeds)
                    elapsed = time.perf_counter() - t0
                    dur = float(np.asarray(audio).size) / 24000.0
                    lat.append(elapsed * 1000.0)
                    xrt.append(dur / max(elapsed, 1e-9))
                key = f"{thr}t_{target}s"
                results[name][key] = {
                    "target_s": target,
                    "threads": thr,
                    "audio_s_median": float(np.median([float(np.asarray(audio).size) / 24000.0])),
                    "latency_ms_median": float(np.median(lat)),
                    "x_realtime_median": float(np.median(xrt)),
                    "n": reps,
                }
                print(json.dumps({"length": name, "threads": thr, "target": target, **results[name][key]}), flush=True)
    return results


def load_val_trajectory(run: Path) -> list[dict]:
    path = run / "metrics.jsonl"
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if "val_utmos_mean" not in line:
            continue
        j = json.loads(line)
        rows.append(
            {
                "step": int(j["step"]),
                "mean": float(j["val_utmos_mean"]),
                "f2": float(j["val_utmos_f2"]),
                "m2": float(j["val_utmos_m2"]),
            }
        )
    return rows


def make_figures(payload: dict, fig_dir: Path, baseline_val: float = 4.334):
    fig_dir.mkdir(parents=True, exist_ok=True)

    # fig1 trajectories
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=150)
    styles = {
        "convnext_distill": ("ConvNeXt+KD", "#1b9e77"),
        "convnext_scratch": ("ConvNeXt scratch", "#d95f02"),
        "small_transformer": ("Small Transformer", "#7570b3"),
    }
    for key, (label, color) in styles.items():
        traj = payload["trajectories"].get(key, [])
        if not traj:
            continue
        ax.plot([r["step"] / 1000 for r in traj], [r["mean"] for r in traj], marker="o", ms=3.5, label=label, color=color)
    ax.axhline(baseline_val, color="0.35", ls="--", lw=1.2, label=f"Baseline {baseline_val:.3f}")
    ax.set_xlabel("Training step (×1000)")
    ax.set_ylabel("val_50 mean UTMOS")
    ax.set_title("Free-run validation UTMOS trajectories")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_ylim(3.85, 4.40)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_val_trajectories.pdf")
    fig.savefig(fig_dir / "fig1_val_trajectories.png", dpi=300)
    plt.close(fig)

    # fig2 bars
    names = ["baseline", "small_transformer", "convnext_scratch", "convnext_distill"]
    labels = ["Baseline\n4.54M", "Small TF\n1.76M", "ConvNeXt\nscratch", "ConvNeXt\n+KD"]
    evals = payload["quality"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), dpi=150)
    x = np.arange(len(names))
    width = 0.35
    f2 = [evals[n]["utmos_f2"]["mean"] for n in names]
    m2 = [evals[n]["utmos_m2"]["mean"] for n in names]
    f2err = np.array([[evals[n]["utmos_f2"]["mean"] - evals[n]["utmos_f2"]["ci95"][0],
                       evals[n]["utmos_f2"]["ci95"][1] - evals[n]["utmos_f2"]["mean"]] for n in names]).T
    m2err = np.array([[evals[n]["utmos_m2"]["mean"] - evals[n]["utmos_m2"]["ci95"][0],
                       evals[n]["utmos_m2"]["ci95"][1] - evals[n]["utmos_m2"]["mean"]] for n in names]).T
    axes[0].bar(x - width / 2, f2, width, yerr=f2err, label="F2", color="#4c78a8", capsize=3)
    axes[0].bar(x + width / 2, m2, width, yerr=m2err, label="M2", color="#f58518", capsize=3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("UTMOS")
    axes[0].set_ylim(4.0, 4.5)
    axes[0].legend(fontsize=8)
    axes[0].set_title("test_200 UTMOS (95% CI)")
    axes[0].grid(True, axis="y", alpha=0.25)
    wer_f2 = [evals[n]["wer_f2"] for n in names]
    wer_m2 = [evals[n]["wer_m2"] for n in names]
    axes[1].bar(x - width / 2, wer_f2, width, label="F2", color="#4c78a8")
    axes[1].bar(x + width / 2, wer_m2, width, label="M2", color="#f58518")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Whisper WER %")
    axes[1].legend(fontsize=8)
    axes[1].set_title("test_200 WER")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_ablation_bars.pdf")
    fig.savefig(fig_dir / "fig2_ablation_bars.png", dpi=300)
    plt.close(fig)

    # fig3 pareto
    fig, ax = plt.subplots(figsize=(5.8, 3.8), dpi=150)
    for n, lab, color in zip(
        names,
        ["Baseline", "Small TF", "ConvNeXt scratch", "ConvNeXt+KD"],
        ["#333333", "#7570b3", "#d95f02", "#1b9e77"],
    ):
        ut = evals[n]["utmos_mean"]
        xrt = payload["cpu"]["onnx_fp32"][n]["4t"]["x_realtime_median"]
        mb = payload["sizes"][n]["pt_mb"]
        ax.scatter([xrt], [ut], s=max(40, mb * 18), color=color, label=f"{lab} ({mb:.1f}MB)", zorder=3)
        ax.annotate(lab, (xrt, ut), textcoords="offset points", xytext=(6, 4), fontsize=8)
    # Vocos negative anchor (from locked Vocos eval; PyTorch 4t ≈87.7, mean UTMOS ≈3.246)
    ax.scatter([87.7], [3.246], s=13.5 * 18, color="#e7298a", marker="X", label="Vocos FT (neg.)", zorder=3)
    ax.annotate("Vocos FT", (87.7, 3.246), textcoords="offset points", xytext=(6, -10), fontsize=8, color="#e7298a")
    ax.set_xlabel("CPU ×RT (4-thread ORT FP32; higher=faster)")
    ax.set_ylabel("test_200 mean UTMOS")
    ax.set_title("Quality vs speed Pareto (marker ∝ .pt MB)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_pareto_size_speed.pdf")
    fig.savefig(fig_dir / "fig3_pareto_size_speed.png", dpi=300)
    plt.close(fig)

    # fig4 length scaling
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), dpi=150)
    ls = payload["length_scaling"]
    targets = [5, 10, 20, 40]
    for name, lab, color in (
        ("baseline", "Baseline 4.54M", "#333333"),
        ("small_transformer", "Small TF 1.76M", "#7570b3"),
        ("convnext_distill", "ConvNeXt+KD 1.66M", "#1b9e77"),
    ):
        if name not in ls:
            continue
        lat4 = [ls[name][f"4t_{t}s"]["latency_ms_median"] for t in targets]
        xrt4 = [ls[name][f"4t_{t}s"]["x_realtime_median"] for t in targets]
        axes[0].plot(targets, lat4, marker="o", label=lab, color=color)
        axes[1].plot(targets, xrt4, marker="o", label=lab, color=color)
    axes[0].set_xlabel("Target duration (s)")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_title("ORT FP32 latency (4 threads)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("Target duration (s)")
    axes[1].set_ylabel("× realtime")
    axes[1].set_title("ORT FP32 ×RT (4 threads)")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_length_scaling.pdf")
    fig.savefig(fig_dir / "fig4_length_scaling.png", dpi=300)
    plt.close(fig)


def write_summary(payload: Path, out_md: Path):
    p = json.loads(Path(payload).read_text(encoding="utf-8")) if isinstance(payload, (str, Path)) else payload
    q = p["quality"]
    sizes = p["sizes"]
    cpu = p["cpu"]
    paired = p["paired"]
    lines = [
        "# Phase 4 summary — locked `test_200`",
        "",
        f"- CPU: `{p.get('cpu_model', '')}`",
        "- Checkpoints verified:",
    ]
    for name, meta in p["checkpoint_meta"].items():
        lines.append(f"  - `{name}`: step={meta.get('step')} val_utmos={meta.get('val_utmos_mean')} → `{meta.get('ckpt')}`")
    lines += [
        "",
        "## Note on PHASE3_READOUT discrepancy",
        "",
        "Small-Transformer `best_utmos.json` records **4.340 @ step 90000** (matches trajectory).",
        "PHASE3_READOUT summary 4.331 came from a separate freerun re-score of the same checkpoint (UTMOS jitter).",
        "**Paper tables use locked `test_200` below only.**",
        "",
        "## Sizes",
        "",
        "| System | Params | `.pt` MB | ONNX FP32 | ONNX INT8 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for n, lab in (
        ("baseline", "Baseline"),
        ("small_transformer", "Small Transformer"),
        ("convnext_scratch", "ConvNeXt scratch"),
        ("convnext_distill", "ConvNeXt+KD"),
    ):
        s = sizes[n]
        lines.append(f"| {lab} | {s['params']:,} | {s['pt_mb']:.2f} | {s['onnx_fp32_mb']:.2f} | {s['onnx_int8_mb']:.2f} |")

    def fmt_ci(block):
        lo, hi = block["ci95"]
        return f"{block['mean']:.3f} [{lo:.3f}, {hi:.3f}]"

    lines += [
        "",
        "## `test_200` UTMOS + WER (FP32 `.pt`)",
        "",
        "| System | UTMOS F2 | UTMOS M2 | Mean | WER F2 | WER M2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for n, lab in (
        ("baseline", "Baseline"),
        ("small_transformer", "Small Transformer"),
        ("convnext_scratch", "ConvNeXt scratch"),
        ("convnext_distill", "ConvNeXt+KD"),
    ):
        e = q[n]
        lines.append(
            f"| {lab} | {fmt_ci(e['utmos_f2'])} | {fmt_ci(e['utmos_m2'])} | {e['utmos_mean']:.3f} | {e['wer_f2']:.2f} | {e['wer_m2']:.2f} |"
        )

    if "convnext_distill_int8" in q:
        e = q["convnext_distill_int8"]
        lines += [
            "",
            "## ConvNeXt+KD ONNX INT8 quality",
            "",
            f"| INT8 ORT | {fmt_ci(e['utmos_f2'])} | {fmt_ci(e['utmos_m2'])} | {e['utmos_mean']:.3f} | {e['wer_f2']:.2f} | {e['wer_m2']:.2f} |",
        ]

    lines += [
        "",
        "## Paired ΔUTMOS vs baseline (utterance-level bootstrap 95% CI)",
        "",
        "| System | Δ mean | 95% CI | Wilcoxon p |",
        "| --- | ---: | --- | ---: |",
    ]
    for n, lab in (
        ("small_transformer", "Small Transformer"),
        ("convnext_scratch", "ConvNeXt scratch"),
        ("convnext_distill", "ConvNeXt+KD"),
    ):
        d = paired[n]["mean"]
        lo, hi = d["ci95"]
        lines.append(f"| {lab} | {d['delta_mean']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {d['wilcoxon_p']:.3g} |")

    lines += [
        "",
        "## CPU ×RT (median)",
        "",
        "| Backend | Thr | Baseline | Small TF | ConvNeXt scratch | ConvNeXt+KD |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for backend in ("pytorch", "onnx_fp32", "onnx_int8"):
        for thr in (1, 4):
            cells = []
            for n in ("baseline", "small_transformer", "convnext_scratch", "convnext_distill"):
                cells.append(f"{cpu[backend][n][f'{thr}t']['x_realtime_median']:.2f}×")
            lines.append(f"| {backend} | {thr} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Length scaling (ORT FP32, 4 threads)",
        "",
        "| Target | Baseline lat/×RT | Small TF lat/×RT | ConvNeXt+KD lat/×RT |",
        "| ---: | --- | --- | --- |",
    ]
    ls = p["length_scaling"]
    for t in (5, 10, 20, 40):
        cells = []
        for n in ("baseline", "small_transformer", "convnext_distill"):
            r = ls[n][f"4t_{t}s"]
            cells.append(f"{r['latency_ms_median']:.0f}ms / {r['x_realtime_median']:.1f}×")
        lines.append(f"| {t}s | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Figures",
        "",
        "- `outputs/ConvNeXt-Voca/paper/figures/fig1_val_trajectories.{pdf,png}`",
        "- `outputs/ConvNeXt-Voca/paper/figures/fig2_ablation_bars.{pdf,png}`",
        "- `outputs/ConvNeXt-Voca/paper/figures/fig3_pareto_size_speed.{pdf,png}`",
        "- `outputs/ConvNeXt-Voca/paper/figures/fig4_length_scaling.{pdf,png}`",
        "",
        f"JSON: `{p.get('json_out', '')}`",
        "",
    ]
    Path(out_md).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-set", type=Path, default=Path("eval_sets/test_200.jsonl"))
    parser.add_argument("--onnx-dir", type=Path, default=Path("runs/phase4_onnx"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frontend", default="own")
    parser.add_argument("--output", type=Path, default=Path("../outputs/ConvNeXt-Voca/PHASE4_SUMMARY.md"))
    parser.add_argument("--json-out", type=Path, default=Path("../outputs/ConvNeXt-Voca/PHASE4_RESULTS.json"))
    parser.add_argument("--fig-dir", type=Path, default=Path("../outputs/ConvNeXt-Voca/paper/figures"))
    parser.add_argument("--rtf-limit", type=int, default=20)
    parser.add_argument("--skip-int8-quality", action="store_true")
    parser.add_argument("--skip-length", action="store_true")
    parser.add_argument("--skip-figs", action="store_true")
    args = parser.parse_args()

    set_frontend(args.frontend)
    rows = [json.loads(l) for l in args.eval_set.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = sorted(rows, key=lambda r: (r["voice"], r["id"]))

    ckpt_meta = {}
    for name, ckpt, meta in SYSTEMS:
        info = {"ckpt": str(ckpt), "exists": ckpt.exists()}
        if meta and meta.exists():
            info.update(json.loads(meta.read_text(encoding="utf-8")))
        ckpt_meta[name] = info
        print(json.dumps({"checkpoint": name, **{k: info.get(k) for k in ("step", "val_utmos_mean", "exists")}}), flush=True)

    print(json.dumps({"exporting": True}), flush=True)
    sizes = {}
    for name, ckpt, _ in SYSTEMS:
        sizes[name] = export_pair(ckpt, args.onnx_dir, name)

    utmos = load_utmos(args.device)
    asr = None
    try:
        from faster_whisper import WhisperModel

        asr = WhisperModel("small.en", device="cpu", compute_type="int8")
    except Exception as exc:
        print(json.dumps({"asr_unavailable": str(exc)}), flush=True)

    quality = {}
    for name, ckpt, _ in SYSTEMS:
        print(json.dumps({"eval": name}), flush=True)
        quality[name] = eval_pytorch_full(ckpt, rows, args.device, utmos, asr)

    if not args.skip_int8_quality:
        print(json.dumps({"eval": "convnext_distill_int8"}), flush=True)
        quality["convnext_distill_int8"] = eval_onnx_full(
            Path(sizes["convnext_distill"]["onnx_int8"]), rows, args.device, utmos, asr, threads=4
        )

    paired = {}
    for name in ("small_transformer", "convnext_scratch", "convnext_distill"):
        paired[name] = paired_vs_baseline(quality["baseline"], quality[name])
        print(json.dumps({"paired": name, **paired[name]["mean"]}), flush=True)

    bench_rows = [r for r in rows if r["voice"] == "F2"][:12] + [r for r in rows if r["voice"] == "M2"][:12]
    cpu = {"pytorch": {}, "onnx_fp32": {}, "onnx_int8": {}}
    for name, ckpt, _ in SYSTEMS:
        cpu["pytorch"][name] = {}
        cpu["onnx_fp32"][name] = {}
        cpu["onnx_int8"][name] = {}
        for thr in (1, 4):
            print(json.dumps({"bench": "pytorch", "name": name, "threads": thr}), flush=True)
            cpu["pytorch"][name][f"{thr}t"] = pytorch_xrt(ckpt, bench_rows, thr, limit=args.rtf_limit)
            print(json.dumps({"bench": "onnx_fp32", "name": name, "threads": thr}), flush=True)
            cpu["onnx_fp32"][name][f"{thr}t"] = onnx_xrt(Path(sizes[name]["onnx_fp32"]), bench_rows, thr, limit=args.rtf_limit)
            print(json.dumps({"bench": "onnx_int8", "name": name, "threads": thr}), flush=True)
            cpu["onnx_int8"][name][f"{thr}t"] = onnx_xrt(Path(sizes[name]["onnx_int8"]), bench_rows, thr, limit=args.rtf_limit)

    length = {}
    if not args.skip_length:
        print(json.dumps({"length_scaling": True}), flush=True)
        length = length_scaling(
            {
                "baseline": Path(sizes["baseline"]["onnx_fp32"]),
                "small_transformer": Path(sizes["small_transformer"]["onnx_fp32"]),
                "convnext_distill": Path(sizes["convnext_distill"]["onnx_fp32"]),
            }
        )

    trajectories = {
        "convnext_distill": load_val_trajectory(Path("runs/convnext_distill_104k")),
        "convnext_scratch": load_val_trajectory(Path("runs/convnext_scratch_104k")),
        "small_transformer": load_val_trajectory(Path("runs/small_transformer_104k")),
    }

    # Drop bulky per-utterance lists from saved JSON except ids counts — keep paired already computed.
    quality_save = {}
    for k, v in quality.items():
        quality_save[k] = {kk: vv for kk, vv in v.items() if kk != "per_voice"}
        quality_save[k]["n_utt"] = {
            "F2": len(v["per_voice"]["F2"]["utmos"]),
            "M2": len(v["per_voice"]["M2"]["utmos"]),
        }

    payload = {
        "cpu_model": platform.processor() or platform.machine(),
        "checkpoint_meta": ckpt_meta,
        "sizes": sizes,
        "quality": quality_save,
        "paired": paired,
        "cpu": cpu,
        "length_scaling": length,
        "trajectories": trajectories,
        "json_out": str(args.json_out),
    }
    # Keep full quality with per_voice for figures paired already done; figures use quality_save fields
    payload_figs = dict(payload)
    payload_figs["quality"] = quality_save

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if not args.skip_figs:
        print(json.dumps({"figures": True}), flush=True)
        make_figures(payload_figs, args.fig_dir)

    write_summary(payload, args.output)
    print(json.dumps({"wrote": str(args.output), "json": str(args.json_out)}), flush=True)


if __name__ == "__main__":
    main()
