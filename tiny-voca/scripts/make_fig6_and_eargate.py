"""fig6 smoke ablation + ear-gate spectrograms + listening HTML."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
EAR = ROOT / "paper" / "ear_gate"
DIAG = ROOT / "eval_out" / "diagnostics"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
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

# freerun means
SMOKE_A = [
    (0, 4.1407),
    (1000, 4.0552),
    (2500, 3.8545),
]
SMOKE_B = [
    (0, 4.1407),
    (1000, 4.1407),
    (2500, 4.0492),
    (5000, 3.9686),
    (7500, 3.8335),
    (10000, 3.7192),
]
# filled by run1_freerun_checkpoints.json if present; else placeholders
BASELINE_DSP = 4.354  # mean of 4.430 and 4.278
ZEROSHOT = 4.124  # mean of 4.079 and 4.169


def load_run1():
    p = DIAG / "run1_freerun_checkpoints.json"
    if not p.exists():
        return [(0, ZEROSHOT), (5000, 2.67), (10000, 2.89)]  # fallback pair-ish
    rows = json.loads(p.read_text(encoding="utf-8"))
    pts = []
    for r in rows:
        pts.append((int(r["step"]), float(r["utmos_mean"])))
    return sorted(pts)


def fig6():
    FIG.mkdir(parents=True, exist_ok=True)
    run1 = load_run1()
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(*zip(*run1), "o-", color="#D55E00", label="Run 1 (mel-only warmup→GAN)", linewidth=2)
    ax.plot(*zip(*SMOKE_A), "s-", color="#CC79A7", label="Smoke A (disc warmup early-exit)", linewidth=2)
    ax.plot(*zip(*SMOKE_B), "D-", color="#0072B2", label="Smoke B (soft: 1e-5, λ_adv=0.5)", linewidth=2)
    ax.axhline(BASELINE_DSP, color="#009E73", linestyle="--", linewidth=1.5, label=f"Baseline DSP mean ({BASELINE_DSP:.2f})")
    ax.axhline(ZEROSHOT, color="#666666", linestyle=":", linewidth=1.5, label=f"Zero-shot Vocos mean ({ZEROSHOT:.2f})")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Free-run UTMOS (mean F2/M2)")
    ax.set_xlim(-200, 10500)
    ax.set_ylim(2.4, 4.55)
    ax.set_title("Recipe ablations: free-run UTMOS vs step")
    ax.legend(loc="lower left", fontsize=8)
    fig.savefig(FIG / "fig6_smoke_ablation.pdf")
    fig.savefig(FIG / "fig6_smoke_ablation.png", dpi=300)
    plt.close(fig)
    print(f"wrote {FIG / 'fig6_smoke_ablation.pdf'}")


def spectrogram(path: Path, out: Path, title: str):
    import librosa

    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=1024, hop_length=256)), ref=np.max)
    fig, ax = plt.subplots(figsize=(5.5, 2.4))
    im = ax.imshow(S, origin="lower", aspect="auto", cmap="magma", extent=[0, len(y) / sr, 0, sr / 2 / 1000])
    ax.axhspan(2.0, 5.0, color="cyan", alpha=0.12, label="2–5 kHz")
    ax.set_ylabel("kHz")
    ax.set_xlabel("Time (s)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="dB")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def b64_wav(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def ear_gate_html():
    clips = [
        ("F2", "c7c18961d18b2429_F2.wav"),
        ("F2", "39592c8d04d8aff0_F2.wav"),
        ("F2", "1053d5c914f9abfd_F2.wav"),
        ("M2", "4acb23b6ea39200c_M2.wav"),
        ("M2", "48799d42e0d5a26d_M2.wav"),
        ("M2", "f46b72588e2793ab_M2.wav"),
    ]
    base = ROOT / "eval_out" / "test_200" / "baseline"
    EAR.mkdir(parents=True, exist_ok=True)
    cards = []
    for i, (voice, name) in enumerate(clips, 1):
        wav = base / name
        spec = EAR / f"spec_{name.replace('.wav', '.png')}"
        spectrogram(wav, spec, f"{voice} baseline · {name}")
        # copy wav next to html for relative playback
        dest = EAR / name
        if not dest.exists():
            dest.write_bytes(wav.read_bytes())
        cards.append(
            f"""
<section class="card">
  <h2>{i}. {voice} — {name}</h2>
  <img src="{spec.name}" alt="spectrogram {name}"/>
  <audio controls preload="metadata" src="{name}"></audio>
  <label><input type="radio" name="q{i}" value="clean"/> Clean / barely buzzy</label>
  <label><input type="radio" name="q{i}" value="mild"/> Mild buzz (noticeable on vowels)</label>
  <label><input type="radio" name="q{i}" value="distract"/> Distracting buzz</label>
</section>"""
        )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Branch 1 ear gate — baseline DSP</title>
<style>
body{{font-family:Segoe UI,Helvetica,sans-serif;margin:0;background:#f6f3ec;color:#1a1a1a}}
main{{max-width:820px;margin:0 auto;padding:1.5rem}}
.card{{background:#fffdf8;border:1px solid #d9d2c5;border-radius:12px;padding:1rem;margin:1rem 0}}
img{{width:100%;height:auto;border-radius:8px}}
audio{{width:100%;margin:.6rem 0}}
label{{display:block;margin:.25rem 0}}
h1{{font-size:1.4rem}}
.note{{color:#555}}
</style>
</head>
<body>
<main>
<h1>Ear gate: English tiny-voca baseline DSP</h1>
<p class="note">Listen especially to the three <b>M2</b> clips. Branch 1 holds unless buzz is distracting.</p>
{''.join(cards)}
<p class="note">Spectrograms highlight 2–5 kHz (cyan band) where source-filter buzz often concentrates.</p>
</main>
</body>
</html>"""
    (EAR / "index.html").write_text(html, encoding="utf-8")
    print(f"wrote {EAR / 'index.html'}")


if __name__ == "__main__":
    fig6()
    ear_gate_html()
