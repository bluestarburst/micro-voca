"""Training-only knowledge distillation from a frozen upstream tiny-voca teacher.

Adds ZERO parameters and ZERO latency at inference: the disposable projector
lives only inside this module and is never written to ``inference.pt``.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .model import TinyVoca


def collect_distill_targets(model: TinyVoca, batch: dict) -> dict[str, torch.Tensor]:
    """Teacher-forced acoustic targets under GT durations (frame-aligned)."""
    m = model
    hidden, token_mask = m.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["speakers"])
    duration_out = m.duration(hidden, token_mask).float()
    frames, frame_mask, lengths = m.expand(hidden, batch["durations"], token_mask, batch["speakers"])
    if not torch.equal(lengths, batch["frame_lengths"]):
        raise ValueError("durations do not sum to the acoustic frame count")
    prosody_hidden, prediction = m.predict_prosody(frames, frame_mask)
    prediction = prediction.float()
    # Match training's teacher-forced decoder path for aligned DSP / hint targets.
    acoustic = m.decode(prosody_hidden, batch["prosody"].to(prosody_hidden.dtype), frame_mask)
    harmonic = m.vocoder.harmonic(acoustic.float())
    noise = m.vocoder.noise(acoustic.float())
    return {
        "dur_log": duration_out[..., 0],
        "pause_logits": duration_out[..., 1],
        "f0_pred": prediction[..., 0],
        "voicing_logits": prediction[..., 1],
        "energy_pred": prediction[..., 2],
        "dsp_params": torch.cat((harmonic, noise), dim=-1),
        "frame_b_hidden": acoustic,
        "token_mask": token_mask,
        "frame_mask": frame_mask,
    }


class TeacherDistillationLoss(nn.Module):
    def __init__(
        self,
        student_dim: int = 128,
        teacher_dim: int = 192,
        w_dur: float = 0.5,
        w_prosody: float = 1.0,
        w_dsp: float = 1.5,
        w_hint: float = 0.5,
    ):
        super().__init__()
        self.proj_b = nn.Linear(student_dim, teacher_dim)
        self.w_dur = w_dur
        self.w_prosody = w_prosody
        self.w_dsp = w_dsp
        self.w_hint = w_hint

    def forward(
        self,
        student: dict[str, torch.Tensor],
        teacher: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        frame_mask = student["frame_mask"].to(dtype=student["f0_pred"].dtype)
        token_mask = student["token_mask"].to(dtype=student["dur_log"].dtype)
        fm = frame_mask.unsqueeze(-1)
        f_denom = frame_mask.sum().clamp_min(1.0)
        p_denom = token_mask.sum().clamp_min(1.0)

        l_dur = (F.smooth_l1_loss(student["dur_log"], teacher["dur_log"].detach(), reduction="none") * token_mask).sum() / p_denom
        l_pause = (
            F.binary_cross_entropy_with_logits(
                student["pause_logits"], torch.sigmoid(teacher["pause_logits"].detach()), reduction="none"
            )
            * token_mask
        ).sum() / p_denom

        l_f0 = (F.l1_loss(student["f0_pred"], teacher["f0_pred"].detach(), reduction="none") * frame_mask).sum() / f_denom
        l_en = (F.l1_loss(student["energy_pred"], teacher["energy_pred"].detach(), reduction="none") * frame_mask).sum() / f_denom
        t_voic = torch.sigmoid(teacher["voicing_logits"].detach())
        l_voic = (
            F.binary_cross_entropy_with_logits(student["voicing_logits"], t_voic, reduction="none") * frame_mask
        ).sum() / f_denom
        l_pros = l_f0 + l_en + 0.5 * l_voic

        l_dsp = (F.l1_loss(student["dsp_params"], teacher["dsp_params"].detach(), reduction="none") * fm).sum() / (
            f_denom * student["dsp_params"].shape[-1]
        )

        s_proj = self.proj_b(student["frame_b_hidden"])
        t_hid = teacher["frame_b_hidden"].detach()
        l_hint = (F.smooth_l1_loss(s_proj, t_hid, reduction="none") * fm).sum() / (f_denom * t_hid.shape[-1])

        total = self.w_dur * (l_dur + 0.5 * l_pause) + self.w_prosody * l_pros + self.w_dsp * l_dsp + self.w_hint * l_hint
        logs = {
            "distill_total": float(total.detach()),
            "distill_dur": float(l_dur.detach()),
            "distill_pause": float(l_pause.detach()),
            "distill_prosody": float(l_pros.detach()),
            "distill_dsp": float(l_dsp.detach()),
            "distill_hint": float(l_hint.detach()),
        }
        return total, logs


def distill_scale(step: int, total_steps: int, weight: float) -> float:
    """Hold full weight for 70% of training, then anneal to 0.25 * weight."""
    if total_steps <= 0:
        return weight
    progress = step / total_steps
    if progress < 0.7:
        return weight
    return weight * (1.0 - 0.75 * ((progress - 0.7) / 0.3))
