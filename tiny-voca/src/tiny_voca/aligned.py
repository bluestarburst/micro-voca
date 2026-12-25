"""GT-duration synthesis with predicted prosody (inference-like DSP buzz)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


@torch.inference_mode()
def aligned_synthesize(
    model,
    tokens: torch.Tensor,
    stress: torch.Tensor,
    durations: torch.Tensor,
    speakers: torch.Tensor,
    seed: int = 0,
    voiced_vowels: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(wave [B, T], lengths_samples [B])`` locked to GT durations.

    Uses predicted pitch/voicing/energy (like free-run), not teacher F0, so the
    DSP mel distribution matches inference while timing matches the recording.
    """
    device = next(model.parameters()).device
    tokens = tokens.to(device)
    stress = stress.to(device)
    durations = durations.to(device)
    speakers = speakers.to(device)
    token_lengths = (tokens > 0).sum(1) if tokens.ndim == 2 else torch.tensor([tokens.numel()], device=device)

    if tokens.ndim == 1:
        tokens = tokens.unsqueeze(0)
        stress = stress.unsqueeze(0)
        durations = durations.unsqueeze(0)
        speakers = speakers.view(1)
        token_lengths = torch.tensor([tokens.shape[1]], device=device)

    hidden, token_mask = model.encode(tokens, stress, token_lengths, speakers)
    frames, frame_mask, frame_lengths = model.expand(hidden, durations, token_mask, speakers)
    if not torch.equal(frame_lengths, durations.sum(1)):
        raise ValueError("durations do not sum to frame lengths")

    prosody_hidden, prosody = model.predict_prosody(frames, frame_mask)
    if voiced_vowels:
        ends = durations.cumsum(1)
        frame = torch.arange(frames.shape[1], device=device)[None].expand(len(frame_lengths), -1).contiguous()
        owner = torch.searchsorted(ends, frame, right=True).clamp(max=tokens.shape[1] - 1)
        vowel = model.vowel_tokens[tokens].gather(1, owner) & frame_mask
        prosody = torch.cat(
            (
                prosody[..., :1],
                torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])[..., None],
                prosody[..., 2:],
            ),
            dim=-1,
        )
    condition = model.hard_prosody(prosody)
    acoustic = model.decode(prosody_hidden, condition, frame_mask)
    noise = pad_sequence(
        [
            torch.randn(int(n) * model.config.hop, generator=torch.Generator().manual_seed(seed + row))
            for row, n in enumerate(frame_lengths)
        ],
        batch_first=True,
    ).to(device)
    wave = model.vocoder(acoustic, model.frequency(prosody[..., 0]), frame_lengths, noise=noise)
    return wave, frame_lengths * model.config.hop
