"""10k-step Vocos recipe-fix smoke (disc warmup + LR ramp + 50/50 mix).

Does NOT use mel-only generator warmup. Avoids bf16 and vocos.decode() grads.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader
from vocos import Vocos

from .eval_vocoder import synthesize
from .infer import load_model, match_frontend, set_frontend
from .losses import Discriminators, discriminator_loss, generator_gan_loss
from .metrics_logger import MetricsLogger
from .train_vocoder import PairCropDataset, pick_fixed_samples


def load_utmos(device: str):
    try:
        return torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()
    except Exception as exc:  # noqa: BLE001
        print(f"UTMOS unavailable: {exc}")
        return None


@torch.inference_mode()
def score_wave_utmos(utmos_model, wave: torch.Tensor, device: str) -> float:
    """wave: 1D float cpu/cuda."""
    audio = wave.detach().float().to(device)
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    audio16 = torchaudio.functional.resample(audio, 24000, 16000)
    return float(utmos_model(audio16, 16000).item())


@torch.inference_mode()
def pair_val_utmos(vocos, pairs: list[dict], device: str, utmos_model, n_per_voice: int = 10) -> dict[str, float]:
    by = {"F2": [], "M2": []}
    for row in pairs:
        v = row.get("voice")
        if v in by and len(by[v]) < n_per_voice:
            by[v].append(row)
    out = {}
    for voice, items in by.items():
        vals = []
        for row in items:
            dsp, _ = sf.read(row["dsp_wav"], dtype="float32")
            t = torch.from_numpy(dsp).unsqueeze(0).to(device)
            pred = vocos.head(vocos.backbone(vocos.feature_extractor(t))).float().squeeze(0)
            vals.append(score_wave_utmos(utmos_model, pred, device))
        out[f"utmos_{voice.lower()}"] = float(np.mean(vals)) if vals else float("nan")
    out["utmos_mean"] = float(np.nanmean([out.get("utmos_f2", np.nan), out.get("utmos_m2", np.nan)]))
    return out


@torch.inference_mode()
def freerun_val_utmos(
    tts,
    vocos,
    rows: list[dict],
    device: str,
    utmos_model,
    n_per_voice: int = 10,
) -> dict[str, float]:
    by = {"F2": [], "M2": []}
    for row in rows:
        v = row.get("voice")
        if v in by and len(by[v]) < n_per_voice:
            by[v].append(row)
    out = {}
    for voice, items in by.items():
        vals = []
        for row in items:
            wave = synthesize(tts, row["text"], voice, vocos, device)
            vals.append(score_wave_utmos(utmos_model, wave, device))
        out[f"utmos_{voice.lower()}"] = float(np.mean(vals)) if vals else float("nan")
    out["utmos_mean"] = float(np.nanmean([out.get("utmos_f2", np.nan), out.get("utmos_m2", np.nan)]))
    return out


def forward_vocos(vocos, mel):
    return vocos.head(vocos.backbone(mel))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-pairs", type=Path, required=True)
    parser.add_argument("--val-pairs", type=Path, required=True)
    parser.add_argument("--freerun-set", type=Path, required=True, help="jsonl with text+voice for free-run val")
    parser.add_argument("--tts-checkpoint", type=Path, default=Path("weights/tiny-voca.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/vocos_smoke_recipe"))
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--disc-warmup-steps", type=int, default=1000)
    parser.add_argument("--disc-warmup-loss-exit", type=float, default=0.8)
    parser.add_argument(
        "--no-disc-warmup-early-exit",
        action="store_true",
        help="Force full disc-warmup-steps (avoid over-sharp critic from early exit)",
    )
    parser.add_argument("--g-ramp-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-g", type=float, default=2e-5)
    parser.add_argument("--lr-d", type=float, default=1e-4)
    parser.add_argument("--lambda-mel", type=float, default=30.0)
    parser.add_argument("--lambda-fm", type=float, default=2.0)
    parser.add_argument("--lambda-adv", type=float, default=1.0, help="Scale on adversarial term (FM untouched)")
    parser.add_argument(
        "--adv-delay-steps",
        type=int,
        default=0,
        help="After G unfreeze, train mel+FM only for this many steps before enabling adv",
    )
    parser.add_argument("--segment", type=int, default=32768)
    parser.add_argument("--pretrained", default="charactr/vocos-mel-24khz")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-val", type=int, default=10, help="clips per voice for each UTMOS val")
    parser.add_argument("--kill-drop", type=float, default=0.25, help="abort if free-run mean drops this much vs step0")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    logger = MetricsLogger(out, config=vars(args), use_wandb=args.wandb)

    set_frontend(os.environ.get("TINY_VOCA_FRONTEND", "own"))
    match_frontend(args.tts_checkpoint)
    tts = load_model(args.tts_checkpoint, device)

    vocos = Vocos.from_pretrained(args.pretrained).to(device)
    for p in vocos.feature_extractor.parameters():
        p.requires_grad_(False)
    disc = Discriminators().to(device)

    gen_params = list(vocos.backbone.parameters()) + list(vocos.head.parameters())
    opt_g = torch.optim.AdamW(gen_params, lr=args.lr_g, betas=(0.8, 0.99), weight_decay=0.01)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=0.0)
    # Cosine only after ramp; we manually set LR during ramp and skip sched during warmup.
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_g, T_max=max(1, args.steps - args.disc_warmup_steps - args.g_ramp_steps), eta_min=1e-6
    )

    loader = DataLoader(
        PairCropDataset(args.train_pairs, segment_samples=args.segment),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device == "cuda",
        drop_last=True,
    )
    it = iter(loader)

    val_pairs = [json.loads(l) for l in args.val_pairs.read_text(encoding="utf-8").splitlines() if l.strip()]
    freerun_rows = [json.loads(l) for l in args.freerun_set.read_text(encoding="utf-8").splitlines() if l.strip()]
    utmos_model = load_utmos(device)
    fixed = pick_fixed_samples(args.val_pairs)

    val_schedule = {0, 1000, 2500, 5000, 7500, 10000} | {args.steps}
    history = []
    step0_freerun = None
    disc_warmup_active_until = args.disc_warmup_steps
    early_exit_warmup = False

    def log_val(step: int) -> dict:
        vocos.eval()
        pair = pair_val_utmos(vocos, val_pairs, device, utmos_model, n_per_voice=args.n_val)
        free = freerun_val_utmos(tts, vocos, freerun_rows, device, utmos_model, n_per_voice=args.n_val)
        vocos.train()
        row = {
            "step": step,
            "pair_f2": pair.get("utmos_f2"),
            "pair_m2": pair.get("utmos_m2"),
            "pair_mean": pair.get("utmos_mean"),
            "freerun_f2": free.get("utmos_f2"),
            "freerun_m2": free.get("utmos_m2"),
            "freerun_mean": free.get("utmos_mean"),
        }
        history.append(row)
        logger.log_scalars(
            "val_pair",
            step,
            {k: v for k, v in pair.items() if np.isfinite(v)},
        )
        logger.log_scalars(
            "val_freerun",
            step,
            {k: v for k, v in free.items() if np.isfinite(v)},
        )
        print(
            f"[val] step={step} pair={pair.get('utmos_mean'):.3f} "
            f"(F2 {pair.get('utmos_f2'):.3f}/M2 {pair.get('utmos_m2'):.3f}) "
            f"freerun={free.get('utmos_mean'):.3f} "
            f"(F2 {free.get('utmos_f2'):.3f}/M2 {free.get('utmos_m2'):.3f})",
            flush=True,
        )
        for voice, prow in fixed.items():
            _, pred = _reconstruct(vocos, prow["dsp_wav"], device)
            logger.log_audio(f"smoke/{voice}_pred", pred[:48000].detach().cpu().numpy(), step)
        (out / "smoke_val_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        return row

    def _reconstruct(vocos_m, dsp_path, device):
        dsp, _ = sf.read(dsp_path, dtype="float32")
        dsp_t = torch.from_numpy(dsp[:48000]).unsqueeze(0).to(device)
        pred = forward_vocos(vocos_m, vocos_m.feature_extractor(dsp_t)).squeeze(0).float().detach().cpu()
        return torch.from_numpy(dsp), pred

    # Step 0 baseline BEFORE any optimizer step
    print("logging step-0 baselines (pair + free-run)...", flush=True)
    row0 = log_val(0)
    step0_freerun = row0["freerun_mean"]

    for step in range(1, args.steps + 1):
        try:
            dsp, gt = next(it)
        except StopIteration:
            it = iter(loader)
            dsp, gt = next(it)
        dsp = dsp.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)

        # Per-sample 50/50: clean copy-synth (gt→gt) vs model pairs (dsp→gt)
        use_gt = torch.rand(gt.size(0), 1, device=device) < 0.5
        in_wav = torch.where(use_gt, gt, dsp)

        with torch.no_grad():
            in_mel = vocos.feature_extractor(in_wav)
            gt_mel = vocos.feature_extractor(gt)

        in_disc_warmup = step <= disc_warmup_active_until

        if in_disc_warmup:
            with torch.no_grad():
                pred = forward_vocos(vocos, in_mel)
        else:
            pred = forward_vocos(vocos, in_mel)

        n = min(pred.shape[-1], gt.shape[-1])
        pred = pred[..., :n]
        gt_c = gt[..., :n]

        # Discriminator always active from step 1
        opt_d.zero_grad(set_to_none=True)
        real = disc(gt_c)
        fake = disc(pred.detach())
        loss_d = discriminator_loss(real, fake)
        loss_d.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
        opt_d.step()
        loss_d_val = float(loss_d.item())

        # Early-exit disc warmup once critic is awake (avoid over-saturating)
        if (
            (not args.no_disc_warmup_early_exit)
            and in_disc_warmup
            and (not early_exit_warmup)
            and loss_d_val < args.disc_warmup_loss_exit
            and step >= 500
        ):
            disc_warmup_active_until = step
            early_exit_warmup = True
            print(f"disc warmup early-exit at step={step} loss_d={loss_d_val:.4f}", flush=True)

        loss_mel_val = 0.0
        loss_g_val = 0.0
        lr_now = 0.0
        if not in_disc_warmup:
            g_step = step - disc_warmup_active_until
            if g_step <= args.g_ramp_steps:
                lr_now = args.lr_g * (g_step / args.g_ramp_steps)
                for pg in opt_g.param_groups:
                    pg["lr"] = lr_now
            else:
                lr_now = float(opt_g.param_groups[0]["lr"])
                sched_g.step()

            opt_g.zero_grad(set_to_none=True)
            # Recompute with grads if we were in no_grad path (shouldn't happen)
            if not pred.requires_grad:
                pred = forward_vocos(vocos, in_mel)
                n = min(pred.shape[-1], gt.shape[-1])
                pred = pred[..., :n]
                gt_c = gt[..., :n]
            pred_mel = vocos.feature_extractor(pred.float())
            t = min(pred_mel.shape[-1], gt_mel.shape[-1])
            loss_mel = F.l1_loss(pred_mel[..., :t], gt_mel[..., :t])
            real = disc(gt_c)
            fake = disc(pred)
            adv, fm = generator_gan_loss(real, fake)
            use_adv = g_step > args.adv_delay_steps
            loss_g = args.lambda_mel * loss_mel + args.lambda_fm * fm
            if use_adv:
                loss_g = loss_g + args.lambda_adv * adv
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(gen_params, 1.0)
            opt_g.step()
            loss_mel_val = float(loss_mel.item())
            loss_g_val = float(loss_g.item())

        if step % 100 == 0 or step == 1:
            logger.log_scalars(
                "train",
                step,
                {
                    "loss_mel": loss_mel_val,
                    "loss_g": loss_g_val,
                    "loss_d": loss_d_val,
                    "lr_g": lr_now if not in_disc_warmup else 0.0,
                    "disc_warmup": float(in_disc_warmup),
                },
            )
            print(
                f"step={step:5d} mel={loss_mel_val:.4f} g={loss_g_val:.4f} d={loss_d_val:.4f} "
                f"warmup={int(in_disc_warmup)} lr_g={lr_now:.2e}",
                flush=True,
            )

        if step in val_schedule:
            row = log_val(step)
            ckpt = out / f"smoke_step_{step:06d}.pt"
            torch.save({"step": step, "state_dict": vocos.state_dict(), "pretrained": args.pretrained}, ckpt)
            # Early kill: free-run crashed vs step 0
            if step in {2500, 5000} and step0_freerun is not None and np.isfinite(row["freerun_mean"]):
                drop = step0_freerun - row["freerun_mean"]
                if drop > args.kill_drop:
                    print(
                        f"EARLY KILL at step={step}: freerun drop {drop:.3f} > {args.kill_drop} "
                        f"(step0={step0_freerun:.3f} now={row['freerun_mean']:.3f})",
                        flush=True,
                    )
                    break

    logger.close()
    summary = {
        "disc_warmup_until": disc_warmup_active_until,
        "early_exit_warmup": early_exit_warmup,
        "history": history,
        "step0_freerun": step0_freerun,
    }
    (out / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("done", json.dumps({k: history[-1] if history else None for k in ["last"]}, indent=2))
    print(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
