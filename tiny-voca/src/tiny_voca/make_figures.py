"""
Generate publication-ready vector PDF + 300 DPI PNG figures from metrics.jsonl,
eval_results.json, and 4 aligned comparison WAV files.

Usage:
  python -m tiny_voca.make_figures --demo --out-dir figures_demo

  python -m tiny_voca.make_figures \
    --metrics runs/vocos_finetune/metrics.jsonl \
    --eval-json eval_out/eval_results.json \
    --gan-start-step 5000 \
    --wavs gt=eval_out/samples/gt.wav dsp=eval_out/samples/dsp.wav \
           zeroshot=eval_out/samples/zeroshot.wav ours=eval_out/samples/ours.wav \
    --out-dir figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    }
)

COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "gray": "#666666",
    "sky": "#56B4E9",
}


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {out_dir / stem}.{{pdf,png}}")


def ema(values: np.ndarray, alpha: float = 0.08) -> np.ndarray:
    out = np.empty_like(values, dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 42):
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    if len(arr) < 2:
        return mean, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean, float(max(mean - lo, hi - mean))


def plot_training_curves(metrics_path: Path, out_dir: Path, gan_start_step: int) -> None:
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tr = [r for r in rows if r["split"] == "train" and "loss_mel" in r]
    va = [r for r in rows if r["split"] == "val"]
    if not tr:
        print("Skipping fig1: no train records found.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))
    steps = np.array([r["step"] for r in tr]) / 1000.0
    mel = np.array([r["loss_mel"] for r in tr])
    ax1.plot(steps, mel, color=COLORS["sky"], alpha=0.35, lw=0.8, label="Train Mel L1 (raw)")
    ax1.plot(steps, ema(mel), color=COLORS["blue"], lw=1.8, label="Train Mel L1 (EMA)")
    if gan_start_step > 0:
        ax1.axvline(
            gan_start_step / 1000.0,
            color=COLORS["gray"],
            ls=":",
            lw=1.2,
            label=f"GAN onset ({gan_start_step // 1000}k)",
        )
    ax1.set_title("(a) Vocos Reconstruction Loss")
    ax1.set_xlabel("Training Steps (×1k)")
    ax1.set_ylabel("Mel L1 Loss")
    ax1.legend(loc="upper right", fontsize=8.5)

    if va and "utmos_mean" in va[0]:
        v_steps = np.array([r["step"] for r in va]) / 1000.0
        u_f2 = np.array([r["utmos_f2"] for r in va])
        u_m2 = np.array([r["utmos_m2"] for r in va])
        u_mean = np.array([r["utmos_mean"] for r in va])
        ax2.plot(v_steps, u_f2, "o--", color=COLORS["orange"], ms=4, lw=1.3, label="F2 (female)")
        ax2.plot(v_steps, u_m2, "s--", color=COLORS["blue"], ms=4, lw=1.3, label="M2 (male)")
        ax2.plot(v_steps, u_mean, "D-", color=COLORS["green"], ms=4.5, lw=2.0, label="Mean")
        best_i = int(np.argmax(u_mean))
        ax2.scatter(
            [v_steps[best_i]],
            [u_mean[best_i]],
            s=120,
            marker="*",
            color="#E69F00",
            edgecolor="black",
            zorder=5,
            label=f"Selected ({int(va[best_i]['step'] // 1000)}k: {u_mean[best_i]:.2f})",
        )
        ax2.set_title("(b) Validation UTMOS & Checkpoint Selection")
        ax2.set_xlabel("Training Steps (×1k)")
        ax2.set_ylabel("UTMOS (higher is better)")
        ax2.legend(loc="lower right", fontsize=8.0)
    else:
        ax2.text(0.5, 0.5, "No validation UTMOS logged yet", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title("(b) Validation UTMOS")

    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_training_curves")


def plot_eval_comparison(eval_data: dict, out_dir: Path) -> None:
    systems = eval_data["systems"]
    keys = list(systems.keys())
    labels = [systems[k]["label"] for k in keys]
    palette = [COLORS["gray"], COLORS["sky"], COLORS["blue"], COLORS["green"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(2)
    width = 0.72 / len(keys)
    for i, k in enumerate(keys):
        m_f2, ci_f2 = bootstrap_ci(systems[k]["utmos_f2"])
        m_m2, ci_m2 = bootstrap_ci(systems[k]["utmos_m2"])
        offset = (i - (len(keys) - 1) / 2.0) * width
        bars = ax1.bar(
            x + offset,
            [m_f2, m_m2],
            width * 0.92,
            yerr=[ci_f2, ci_m2],
            capsize=3,
            color=palette[i % len(palette)],
            label=labels[i],
        )
        for b, val in zip(bars, [m_f2, m_m2]):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                val + max(ci_f2, ci_m2) + 0.04,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Voice F2", "Voice M2"])
    ax1.set_ylabel("UTMOS (95% bootstrap CI)")
    ax1.set_title("(a) Per-Voice Naturalness (UTMOS ↑)")
    ymin = min(min(systems[k]["utmos_f2"] + systems[k]["utmos_m2"]) for k in keys)
    ax1.set_ylim(max(1.0, ymin - 0.5), 4.75)
    ax1.legend(loc="lower right", fontsize=7.8)

    for i, k in enumerate(keys):
        offset = (i - (len(keys) - 1) / 2.0) * width
        vals = [systems[k]["wer_f2"], systems[k]["wer_m2"]]
        bars = ax2.bar(x + offset, vals, width * 0.92, color=palette[i % len(palette)])
        for b, val in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, val + 0.05, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Voice F2", "Voice M2"])
    ax2.set_ylabel("Whisper WER % (lower is better)")
    ax2.set_title("(b) Intelligibility Guardrail (WER ↓)")
    max_wer = max(max(systems[k]["wer_f2"], systems[k]["wer_m2"]) for k in keys)
    ax2.set_ylim(0, max_wer * 1.45 + 0.5)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_eval_comparison")


def plot_pareto_rtf(eval_data: dict, out_dir: Path) -> None:
    systems = eval_data["systems"]
    meta = eval_data.get("meta", {})
    palette = [COLORS["gray"], COLORS["sky"], COLORS["blue"], COLORS["green"]]

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for i, (k, s) in enumerate(systems.items()):
        all_utmos = list(s["utmos_f2"]) + list(s["utmos_m2"])
        mean_u, ci_u = bootstrap_ci(all_utmos)
        xrt = float(s["x_realtime_4t"])
        disk = float(s["disk_mb"])
        ax.errorbar(
            xrt,
            mean_u,
            yerr=ci_u,
            fmt="o",
            markersize=8 + np.sqrt(disk) * 0.45,
            color=palette[i % len(palette)],
            ecolor=palette[i % len(palette)],
            capsize=3,
            markeredgecolor="black",
            markeredgewidth=0.7,
            zorder=4,
        )
        ax.annotate(
            f"{s['label']}\n({disk:.1f} MB, {xrt:.1f}× RT)",
            xy=(xrt, mean_u),
            xytext=(8, 6 if i % 2 == 0 else -22),
            textcoords="offset points",
            fontsize=8.0,
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7),
        )

    ax.axvline(1.0, color=COLORS["orange"], ls=":", lw=1.1, label="1× Realtime threshold")
    cpu = meta.get("cpu_model", "CPU")
    threads = meta.get("num_threads", 4)
    ax.set_xlabel(f"CPU Throughput (× Realtime, {threads} threads — {cpu})")
    ax.set_ylabel("Mean UTMOS across F2 + M2 (95% CI)")
    ax.set_title("Quality vs. CPU Speed Trade-off")
    ax.margins(x=0.22, y=0.25)
    ax.legend(loc="lower left", fontsize=8.0)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_pareto_rtf")


def compute_log_spec(wav: np.ndarray, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    t = torch.from_numpy(wav.astype(np.float32))
    window = torch.hann_window(n_fft)
    stft = torch.stft(t, n_fft=n_fft, hop_length=hop, window=window, return_complex=True)
    return stft.abs().numpy()


def plot_spectrograms(wav_map: dict[str, Path], out_dir: Path, max_freq_hz: int = 8000) -> None:
    if not wav_map:
        return
    pretty = {
        "gt": "Ground Truth Recording",
        "dsp": "Baseline tiny-voca (DSP)",
        "zeroshot": "+ Zero-Shot Vocos",
        "ours": "+ Fine-Tuned Vocos (Ours)",
    }
    order = [k for k in ("gt", "dsp", "zeroshot", "ours") if k in wav_map] + [
        k for k in wav_map if k not in ("gt", "dsp", "zeroshot", "ours")
    ]
    specs, sr_ref = [], 24000
    for key in order:
        wav, sr = sf.read(wav_map[key], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        sr_ref = sr
        specs.append((pretty.get(key, key), compute_log_spec(wav)))

    global_max = max(s.max() for _, s in specs) + 1e-8
    n_bins = specs[0][1].shape[0]
    freqs = np.linspace(0, sr_ref / 2.0, n_bins)
    freq_mask = freqs <= max_freq_hz

    fig, axes = plt.subplots(len(specs), 1, figsize=(8.5, 1.85 * len(specs)), sharex=True)
    if len(specs) == 1:
        axes = [axes]

    im = None
    for ax, (title, mag) in zip(axes, specs):
        db = 20.0 * np.log10(np.maximum(mag / global_max, 1e-5))
        db = db[freq_mask, :]
        dur_sec = db.shape[1] * 256 / sr_ref
        im = ax.imshow(
            db,
            origin="lower",
            aspect="auto",
            cmap="magma",
            vmin=-75.0,
            vmax=0.0,
            extent=[0, dur_sec, 0, max_freq_hz / 1000.0],
        )
        ax.set_ylabel("kHz")
        ax.set_title(title, loc="left", fontsize=9.5, pad=3)
        ax.grid(False)

    axes[-1].set_xlabel("Time (seconds)")
    cbar = fig.colorbar(im, ax=axes, pad=0.015, aspect=30)
    cbar.set_label("Magnitude (dB rel. peak)")
    fig.suptitle("Qualitative Spectral Comparison (0–8 kHz, Shared dB Scale)", y=1.01, fontweight="bold")
    save_fig(fig, out_dir, "fig4_spectrograms")


def plot_delta_utmos(eval_data: dict, out_dir: Path) -> None:
    systems = eval_data["systems"]
    if "baseline_dsp" not in systems:
        return
    ours_key = "finetuned_vocos_fp32" if "finetuned_vocos_fp32" in systems else None
    if ours_key is None:
        for k in systems:
            if k != "baseline_dsp" and "finetuned" in k:
                ours_key = k
                break
    if ours_key is None or ours_key == "baseline_dsp":
        return

    base, ours = systems["baseline_dsp"], systems[ours_key]
    df2 = np.asarray(ours["utmos_f2"]) - np.asarray(base["utmos_f2"])
    dm2 = np.asarray(ours["utmos_m2"]) - np.asarray(base["utmos_m2"])

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    bins = np.linspace(min(df2.min(), dm2.min()) - 0.05, max(df2.max(), dm2.max()) + 0.05, 28)
    ax.hist(
        df2,
        bins=bins,
        alpha=0.55,
        color=COLORS["orange"],
        label=f"F2 (mean {df2.mean():+.2f}, win {(df2 > 0).mean() * 100:.0f}%)",
    )
    ax.hist(
        dm2,
        bins=bins,
        alpha=0.55,
        color=COLORS["blue"],
        label=f"M2 (mean {dm2.mean():+.2f}, win {(dm2 > 0).mean() * 100:.0f}%)",
    )
    ax.axvline(0.0, color="black", ls="--", lw=1.2)
    ax.set_xlabel(f"Δ UTMOS ({ours['label']} − {base['label']})")
    ax.set_ylabel("Number of Test Utterances")
    ax.set_title("Per-Utterance Paired Naturalness Gain")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig5_delta_utmos")


def generate_demo_artifacts(tmp_dir: Path):
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    metrics_path = tmp_dir / "metrics.jsonl"
    with open(metrics_path, "w", encoding="utf-8") as f:
        for step in range(200, 60001, 200):
            mel = 0.55 * np.exp(-step / 14000) + 0.16 + rng.normal(0, 0.012)
            f.write(json.dumps({"split": "train", "step": step, "loss_mel": float(mel), "loss_g": float(mel * 45)}) + "\n")
            if step % 5000 == 0:
                prog = 1.0 - np.exp(-step / 20000)
                u_f2 = 3.45 + 0.34 * prog + rng.normal(0, 0.02)
                u_m2 = 3.52 + 0.38 * prog + rng.normal(0, 0.02)
                f.write(
                    json.dumps(
                        {
                            "split": "val",
                            "step": step,
                            "utmos_f2": float(u_f2),
                            "utmos_m2": float(u_m2),
                            "utmos_mean": float(0.5 * (u_f2 + u_m2)),
                            "loss_mel": float(0.4 * np.exp(-step / 14000) + 0.18),
                        }
                    )
                    + "\n"
                )

    base_f2 = rng.normal(3.45, 0.18, 100)
    base_m2 = rng.normal(3.52, 0.16, 100)
    eval_obj = {
        "meta": {"cpu_model": "Demo CPU", "num_threads": 4, "runtime": "pytorch", "test_utterances_per_voice": 100},
        "systems": {
            "baseline_dsp": {
                "label": "tiny-voca (DSP)",
                "params_m": 4.54,
                "disk_mb": 18.2,
                "x_realtime_1t": 40.0,
                "x_realtime_4t": 68.0,
                "wer_f2": 1.38,
                "wer_m2": 1.29,
                "utmos_f2": base_f2.tolist(),
                "utmos_m2": base_m2.tolist(),
            },
            "zeroshot_vocos": {
                "label": "+ Zero-Shot Vocos",
                "params_m": 18.04,
                "disk_mb": 72.4,
                "x_realtime_1t": 12.0,
                "x_realtime_4t": 27.5,
                "wer_f2": 1.52,
                "wer_m2": 1.44,
                "utmos_f2": (base_f2 + rng.normal(0.05, 0.12, 100)).tolist(),
                "utmos_m2": (base_m2 + rng.normal(0.10, 0.12, 100)).tolist(),
            },
            "finetuned_vocos_fp32": {
                "label": "+ Fine-Tuned Vocos (FP32)",
                "params_m": 18.04,
                "disk_mb": 72.4,
                "x_realtime_1t": 12.0,
                "x_realtime_4t": 27.5,
                "wer_f2": 1.35,
                "wer_m2": 1.28,
                "utmos_f2": (base_f2 + rng.normal(0.32, 0.10, 100)).tolist(),
                "utmos_m2": (base_m2 + rng.normal(0.38, 0.09, 100)).tolist(),
            },
            "finetuned_vocos_int8": {
                "label": "+ Fine-Tuned Vocos (INT8)",
                "params_m": 18.04,
                "disk_mb": 35.4,
                "x_realtime_1t": 20.0,
                "x_realtime_4t": 43.0,
                "wer_f2": 1.37,
                "wer_m2": 1.30,
                "utmos_f2": (base_f2 + rng.normal(0.30, 0.10, 100)).tolist(),
                "utmos_m2": (base_m2 + rng.normal(0.36, 0.10, 100)).tolist(),
            },
        },
    }
    eval_path = tmp_dir / "eval_results.json"
    eval_path.write_text(json.dumps(eval_obj), encoding="utf-8")

    t = np.linspace(0, 2.0, 48000, dtype=np.float32)
    wavs = {}
    for name, harm in [("gt", 6), ("dsp", 18), ("zeroshot", 10), ("ours", 7)]:
        sig = sum((0.4 / k) * np.sin(2 * np.pi * (220 * k) * t) for k in range(1, harm))
        p = tmp_dir / f"{name}.wav"
        sf.write(p, (sig / (np.abs(sig).max() + 1e-6) * 0.6).astype(np.float32), 24000)
        wavs[name] = p
    return metrics_path, eval_path, wavs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metrics", type=Path)
    p.add_argument("--eval-json", type=Path)
    p.add_argument("--gan-start-step", type=int, default=5000)
    p.add_argument("--wavs", nargs="*", default=[], help="key=path pairs, e.g. gt=a.wav dsp=b.wav")
    p.add_argument("--out-dir", type=Path, default=Path("figures"))
    p.add_argument("--demo", action="store_true", help="Verify all 5 plots using synthetic data")
    args = p.parse_args()

    if args.demo:
        metrics_path, eval_path, wav_map = generate_demo_artifacts(args.out_dir / "_demo_inputs")
    else:
        metrics_path = args.metrics
        eval_path = args.eval_json
        wav_map = {kv.split("=", 1)[0]: Path(kv.split("=", 1)[1]) for kv in args.wavs}

    if metrics_path and metrics_path.exists():
        plot_training_curves(metrics_path, args.out_dir, args.gan_start_step)
    if eval_path and eval_path.exists():
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
        plot_eval_comparison(eval_data, args.out_dir)
        plot_pareto_rtf(eval_data, args.out_dir)
        plot_delta_utmos(eval_data, args.out_dir)
    if wav_map:
        plot_spectrograms(wav_map, args.out_dir)


if __name__ == "__main__":
    main()
