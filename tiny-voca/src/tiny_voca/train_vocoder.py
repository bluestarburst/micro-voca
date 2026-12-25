"""Fine-tune pretrained Vocos as a neural postfilter on aligned DSP→GT pairs."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from vocos import Vocos

from .losses import Discriminators, discriminator_loss, generator_gan_loss
from .metrics_logger import MetricsLogger


class PairCropDataset(Dataset):
    def __init__(self, pairs_jsonl: str | Path, segment_samples: int = 32768):
        self.rows = [json.loads(line) for line in Path(pairs_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
        self.seg = segment_samples

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        dsp, sr1 = sf.read(row["dsp_wav"], dtype="float32")
        gt, sr2 = sf.read(row["gt_wav"], dtype="float32")
        assert sr1 == 24000 and sr2 == 24000
        n = min(len(dsp), len(gt))
        if n >= self.seg:
            start = random.randint(0, n - self.seg)
            dsp = dsp[start : start + self.seg]
            gt = gt[start : start + self.seg]
        else:
            pad = self.seg - n
            dsp = np.pad(dsp[:n], (0, pad))
            gt = np.pad(gt[:n], (0, pad))
        return torch.from_numpy(dsp.copy()), torch.from_numpy(gt.copy())


def pick_fixed_samples(pairs_jsonl: Path) -> dict[str, dict]:
    """One F2 and one M2 clip for TensorBoard A/B listening."""
    rows = [json.loads(line) for line in pairs_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    fixed = {}
    for row in rows:
        voice = row.get("voice", "")
        if voice in ("F2", "M2") and voice not in fixed:
            fixed[voice] = row
        if len(fixed) == 2:
            break
    return fixed


@torch.inference_mode()
def reconstruct(vocos, dsp_path: str, device: str, max_samples: int = 48000) -> tuple[torch.Tensor, torch.Tensor]:
    dsp, _ = sf.read(dsp_path, dtype="float32")
    dsp = dsp[:max_samples]
    dsp_t = torch.from_numpy(dsp).unsqueeze(0).to(device)
    mel = vocos.feature_extractor(dsp_t)
    pred = vocos.head(vocos.backbone(mel)).squeeze(0).float().cpu()
    return torch.from_numpy(dsp), pred


@torch.inference_mode()
def quick_val_mel(vocos, pairs_jsonl: Path, device: str, n: int = 16) -> float:
    rows = [json.loads(line) for line in pairs_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()][:n]
    losses = []
    for row in rows:
        dsp, _ = sf.read(row["dsp_wav"], dtype="float32")
        gt, _ = sf.read(row["gt_wav"], dtype="float32")
        n_samp = min(len(dsp), len(gt), 32768)
        dsp_t = torch.from_numpy(dsp[:n_samp]).unsqueeze(0).to(device)
        gt_t = torch.from_numpy(gt[:n_samp]).unsqueeze(0).to(device)
        mel_in = vocos.feature_extractor(dsp_t)
        pred = vocos.head(vocos.backbone(mel_in))
        m = min(pred.shape[-1], gt_t.shape[-1])
        pred_mel = vocos.feature_extractor(pred[..., :m].float())
        gt_mel = vocos.feature_extractor(gt_t[..., :m])
        t = min(pred_mel.shape[-1], gt_mel.shape[-1])
        losses.append(F.l1_loss(pred_mel[..., :t], gt_mel[..., :t]).item())
    return float(np.mean(losses)) if losses else float("inf")


@torch.inference_mode()
def quick_val_utmos(vocos, pairs_jsonl: Path, device: str, utmos_model, n_per_voice: int = 16) -> dict[str, float]:
    if utmos_model is None:
        return {"utmos_f2": float("nan"), "utmos_m2": float("nan"), "utmos_mean": float("nan")}
    import torchaudio

    rows = [json.loads(line) for line in pairs_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_voice = {"F2": [], "M2": []}
    for row in rows:
        v = row.get("voice")
        if v in by_voice and len(by_voice[v]) < n_per_voice:
            by_voice[v].append(row)

    scores = {}
    for voice, items in by_voice.items():
        vals = []
        for row in items:
            dsp, _ = sf.read(row["dsp_wav"], dtype="float32")
            dsp_t = torch.from_numpy(dsp[: 24000 * 4]).unsqueeze(0).to(device)
            mel = vocos.feature_extractor(dsp_t)
            pred = vocos.head(vocos.backbone(mel)).float()
            audio16 = torchaudio.functional.resample(pred, 24000, 16000)
            vals.append(float(utmos_model(audio16, 16000).item()))
        scores[f"utmos_{voice.lower()}"] = float(np.mean(vals)) if vals else float("nan")
    scores["utmos_mean"] = float(np.nanmean([scores.get("utmos_f2", np.nan), scores.get("utmos_m2", np.nan)]))
    return scores


def dropped_too_far(start: float, score: float, limit: float) -> bool:
    """Whether ``score`` is more than ``limit`` below ``start``. Never true without two real scores."""
    return bool(np.isfinite(start) and np.isfinite(score) and start - score > limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-pairs", type=Path, required=True)
    parser.add_argument("--val-pairs", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/vocos_finetune"))
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--gan-start-step", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr-g", type=float, default=1e-4)
    parser.add_argument("--lr-d", type=float, default=1e-4)
    parser.add_argument("--lambda-mel", type=float, default=45.0)
    parser.add_argument("--lambda-fm", type=float, default=2.0)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--segment", type=int, default=32768)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pretrained", default="charactr/vocos-mel-24khz")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb", action="store_true", help="Mirror to W&B only if WANDB_API_KEY is set")
    parser.add_argument("--no-utmos-val", action="store_true", help="Skip UTMOS during training (faster); also turns off early stopping")
    parser.add_argument("--max-utmos-drop", type=float, default=0.25,
                        help="Stop when validation UTMOS is this far below the untrained starting model ('inf' never stops)")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = args.out_dir
    logger = MetricsLogger(out, config=vars(args), use_wandb=args.wandb)

    vocos = Vocos.from_pretrained(args.pretrained).to(device)
    for p in vocos.feature_extractor.parameters():
        p.requires_grad_(False)

    disc = Discriminators().to(device)
    opt_g = torch.optim.AdamW(
        list(vocos.backbone.parameters()) + list(vocos.head.parameters()),
        lr=args.lr_g,
        betas=(0.8, 0.99),
        weight_decay=0.01,
    )
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=0.0)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=1e-5)

    loader = DataLoader(
        PairCropDataset(args.train_pairs, segment_samples=args.segment),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device == "cuda",
        drop_last=True,
    )
    it = iter(loader)
    best = {"step": 0, "val_mel": float("inf"), "utmos_mean": float("-inf"), "path": None}
    fixed = pick_fixed_samples(args.val_pairs)

    utmos_model = None
    if not args.no_utmos_val:
        try:
            utmos_model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()
        except Exception as exc:
            print(f"UTMOS val disabled: {exc}")

    # Log baseline DSP / GT once for TensorBoard A/B
    for voice, row in fixed.items():
        dsp, _ = sf.read(row["dsp_wav"], dtype="float32")
        gt, _ = sf.read(row["gt_wav"], dtype="float32")
        logger.log_audio(f"val/{voice}_dsp_baseline", dsp[:48000], 0)
        logger.log_audio(f"val/{voice}_gt", gt[:48000], 0)

    # Score the starting model with the checks used below. A fine-tune that ends up well under it is not worth finishing.
    start = {"loss_mel": quick_val_mel(vocos, args.val_pairs, device),
             **quick_val_utmos(vocos, args.val_pairs, device, utmos_model)}
    logger.log_scalars("val", 0, {k: v for k, v in start.items() if np.isfinite(v)})
    print(f"starting model {start}", flush=True)
    if not np.isfinite(start["utmos_mean"]):
        print("no UTMOS for the starting model: early stopping is off", flush=True)

    for step in range(1, args.steps + 1):
        try:
            dsp, gt = next(it)
        except StopIteration:
            it = iter(loader)
            dsp, gt = next(it)
        dsp = dsp.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)
        use_gan = step >= args.gan_start_step

        # Vocos ISTFT breaks under bf16 autocast; decode() is inference_mode.
        with torch.no_grad():
            mel_in = vocos.feature_extractor(dsp)
            mel_gt = vocos.feature_extractor(gt)

        pred = vocos.head(vocos.backbone(mel_in))
        n = min(pred.shape[-1], gt.shape[-1])
        pred = pred[..., :n]
        gt_c = gt[..., :n]

        loss_d_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            real = disc(gt_c)
            fake = disc(pred.detach())
            loss_d = discriminator_loss(real, fake)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()
            sched_d.step()
            loss_d_val = float(loss_d.item())

        opt_g.zero_grad(set_to_none=True)
        pred_mel = vocos.feature_extractor(pred.float())
        t = min(pred_mel.shape[-1], mel_gt.shape[-1])
        loss_mel = F.l1_loss(pred_mel[..., :t], mel_gt[..., :t])
        loss_g = args.lambda_mel * loss_mel
        if use_gan:
            real = disc(gt_c)
            fake = disc(pred)
            adv, fm = generator_gan_loss(real, fake)
            loss_g = loss_g + adv + args.lambda_fm * fm
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(list(vocos.backbone.parameters()) + list(vocos.head.parameters()), 1.0)
        opt_g.step()
        sched_g.step()

        if step % args.log_every == 0 or step == 1:
            logger.log_scalars(
                "train",
                step,
                {
                    "loss_mel": float(loss_mel.item()),
                    "loss_g": float(loss_g.item()),
                    "loss_d": loss_d_val,
                    "lr_g": float(sched_g.get_last_lr()[0]),
                },
            )
            print(
                f"step={step:6d} mel={loss_mel.item():.4f} g={loss_g.item():.4f} d={loss_d_val:.4f}",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            ckpt_path = out / f"vocos_step_{step:06d}.pt"
            torch.save({"step": step, "state_dict": vocos.state_dict(), "pretrained": args.pretrained}, ckpt_path)
            val_mel = quick_val_mel(vocos, args.val_pairs, device)
            utmos = quick_val_utmos(vocos, args.val_pairs, device, utmos_model)
            val_metrics = {"loss_mel": val_mel, **utmos}
            logger.log_scalars("val", step, {k: v for k, v in val_metrics.items() if np.isfinite(v)})
            print(f"checkpoint {ckpt_path.name} val_mel={val_mel:.4f} utmos={utmos}", flush=True)

            for voice, row in fixed.items():
                _, pred_wav = reconstruct(vocos, row["dsp_wav"], device)
                logger.log_audio(f"val/{voice}_pred", pred_wav[:48000], step)

            score = utmos.get("utmos_mean", float("-inf"))
            better = (np.isfinite(score) and score > best["utmos_mean"]) or (
                not np.isfinite(score) and val_mel < best["val_mel"]
            )
            if better:
                best = {"step": step, "val_mel": val_mel, "utmos_mean": score, "path": str(ckpt_path)}
                (out / "best_ckpt.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
                torch.save({"step": step, "state_dict": vocos.state_dict(), "pretrained": args.pretrained}, out / "best.pt")

            if step < args.steps and dropped_too_far(start["utmos_mean"], score, args.max_utmos_drop):
                stopped = {"step": step, "utmos_mean": score, "start_utmos_mean": start["utmos_mean"],
                           "max_utmos_drop": args.max_utmos_drop}
                (out / "early_stop.json").write_text(json.dumps(stopped, indent=2), encoding="utf-8")
                print(f"EARLY STOP {json.dumps(stopped)}", flush=True)
                break

    logger.close()
    print("done", best)


if __name__ == "__main__":
    main()
