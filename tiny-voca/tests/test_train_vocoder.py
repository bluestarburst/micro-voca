"""Early stopping of the Vocos fine-tune, with stand-ins for the pretrained models."""

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn

NEEDED = ("vocos", "torchaudio", "soundfile", "tensorboard")
MISSING = [name for name in NEEDED if importlib.util.find_spec(name) is None]


class TinyVocos(nn.Module):
    """Same three parts as Vocos: frames of 256 samples in, a waveform out."""

    def __init__(self):
        super().__init__()
        self.feature_extractor = Frames()
        self.backbone = nn.Conv1d(256, 8, 1)
        self.head = Join()


class Frames(nn.Module):
    def forward(self, wave):
        return wave.unfold(-1, 256, 256).transpose(1, 2)


class Join(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = nn.Conv1d(8, 256, 1)

    def forward(self, hidden):
        return self.out(hidden).transpose(1, 2).flatten(1)


class ScriptedUtmos(nn.Module):
    """Returns the given score for both voices at each validation in turn."""

    def __init__(self, scores):
        super().__init__()
        self.scores = iter([score for score in scores for _ in ("F2", "M2")])

    def forward(self, wave, rate):
        return torch.tensor([next(self.scores)])


@unittest.skipIf(MISSING, f"needs {', '.join(MISSING)}")
class EarlyStopTests(unittest.TestCase):
    def fine_tune(self, scores, *extra):
        """Train for up to 4 steps with a validation after each one. Returns the run directory."""
        import soundfile
        from tiny_voca import train_vocoder

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        rows = []
        for voice in ("F2", "M2"):
            path = root / f"{voice}.wav"
            soundfile.write(path, 0.1 * np.sin(np.arange(4096) / 10, dtype=np.float32), 24000)
            rows.append({"voice": voice, "dsp_wav": str(path), "gt_wav": str(path)})
        pairs = root / "pairs.jsonl"
        pairs.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        run = root / "run"
        arguments = ["train_vocoder", "--train-pairs", str(pairs), "--val-pairs", str(pairs), "--out-dir", str(run), "--steps", "4",
                     "--save-every", "1", "--gan-start-step", "100", "--batch-size", "2", "--segment", "2048", *extra]
        with mock.patch.object(sys, "argv", arguments), \
                mock.patch.object(train_vocoder.Vocos, "from_pretrained", lambda name: TinyVocos()), \
                mock.patch.object(torch.hub, "load", lambda *a, **k: ScriptedUtmos(scores)), \
                mock.patch.object(torch.cuda, "is_available", lambda: False):
            train_vocoder.main()
        return run

    def steps_saved(self, run):
        return sorted(int(path.stem[-6:]) for path in run.glob("vocos_step_*.pt"))

    def test_stops_at_the_first_validation_far_below_the_starting_model(self):
        run = self.fine_tune([4.0, 3.9, 3.0])
        self.assertEqual(self.steps_saved(run), [1, 2])
        stopped = json.loads((run / "early_stop.json").read_text())
        self.assertEqual((stopped["step"], stopped["start_utmos_mean"], stopped["utmos_mean"]), (2, 4.0, 3.0))
        # The best checkpoint is still the best trained one.
        self.assertEqual(json.loads((run / "best_ckpt.json").read_text())["step"], 1)
        records = [json.loads(line) for line in (run / "logger_metrics.jsonl").read_text().splitlines()]
        self.assertEqual([r["step"] for r in records if r["split"] == "val"], [0, 1, 2])

    def test_a_small_drop_or_an_infinite_limit_trains_to_the_end(self):
        for scores, extra in (([4.0, 3.8, 3.8, 3.9, 4.1], ()), ([4.0, 1.0, 1.0, 1.0, 1.0], ("--max-utmos-drop", "inf")),
                              ([], ("--no-utmos-val",))):
            with self.subTest(extra=extra):
                run = self.fine_tune(scores, *extra)
                self.assertEqual(self.steps_saved(run), [1, 2, 3, 4])
                self.assertFalse((run / "early_stop.json").exists())

    def test_a_missing_score_never_stops_a_run(self):
        from tiny_voca.train_vocoder import dropped_too_far
        self.assertTrue(dropped_too_far(4.0, 3.7, 0.25))
        self.assertFalse(dropped_too_far(4.0, 3.75, 0.25))
        self.assertFalse(dropped_too_far(math.nan, 1.0, 0.25))
        self.assertFalse(dropped_too_far(4.0, math.nan, 0.25))


if __name__ == "__main__":
    unittest.main()
