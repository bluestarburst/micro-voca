import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from helpers import small_config
from tiny_voca import scoring
from tiny_voca.model import TinyVoca
from tiny_voca.scoring import cached, score_checkpoint, score_key
from tiny_voca.train import export_model

ROWS = [{"id": "a", "voice": "F2", "text": "Hello there."}, {"id": "b", "voice": "M2", "text": "Good morning."}]


class ScoreCacheTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cache = self.root / "cache"
        self.ckpt = self.root / "best_utmos.pt"
        # The phonemizer needs its data files and is not what is tested here.
        runtime = mock.patch.object(scoring, "frontend_runtime", lambda: {"phonemizer": "build-1"})
        runtime.start()
        self.addCleanup(runtime.stop)

    def save(self, seed):
        torch.manual_seed(seed)
        export_model(TinyVoca(small_config()), self.ckpt, step=seed)

    def score(self, rows=ROWS, cache="default", asr=None):
        """Scores, and how many sentences had to be spoken to get them."""
        def speak(model, text, voice, peak):
            total = sum(float(p.detach().abs().sum()) for p in model.parameters())
            return torch.full((2400,), total / 1e6), None
        utmos = mock.Mock(side_effect=lambda wave, rate: wave.mean())
        with mock.patch.object(scoring, "speak_text", side_effect=speak) as spoken:
            result = score_checkpoint(self.ckpt, rows, "cpu", utmos, asr, self.cache if cache == "default" else cache)
        return result, spoken.call_count

    def test_second_scoring_returns_the_same_numbers_without_speaking(self):
        self.save(1)
        first, spoken = self.score()
        self.assertEqual(spoken, 2)
        self.assertEqual([first["F2"]["ids"], first["M2"]["ids"]], [["a"], ["b"]])
        self.assertEqual(self.score(), (first, 0))
        copy = self.root / "renamed.pt"    # the name does not matter, the content does
        self.ckpt.rename(copy)
        self.ckpt = copy
        self.assertEqual(self.score(), (first, 0))
        self.assertEqual(self.score(cache=None), (first, 2))

    def test_a_new_checkpoint_under_the_same_name_is_scored_again(self):
        self.save(1)
        first, _ = self.score()
        self.save(2)
        second, spoken = self.score()
        self.assertEqual(spoken, 2)
        self.assertNotEqual(first, second)

    def test_sentences_settings_and_code_are_part_of_the_key(self):
        self.save(1)
        base = score_key("pytorch", self.ckpt, ROWS, "cpu", True, True)
        edited = [{**ROWS[0], "text": "Hello here."}, ROWS[1]]
        keys = [base, score_key("onnx", self.ckpt, ROWS, "cpu", True, True), score_key("pytorch", self.ckpt, edited, "cpu", True, True),
                score_key("pytorch", self.ckpt, ROWS[:1], "cpu", True, True), score_key("pytorch", self.ckpt, ROWS, "cuda", True, True),
                score_key("pytorch", self.ckpt, ROWS, "cpu", True, False), score_key("pytorch", self.ckpt, ROWS, "cpu", True, True, threads=4)]
        with mock.patch.object(scoring, "frontend_runtime", lambda: {"phonemizer": "build-2"}):
            keys.append(score_key("pytorch", self.ckpt, ROWS, "cpu", True, True))
        with mock.patch.dict(scoring.ASR, beam_size=5):
            keys.append(json.loads(json.dumps(score_key("pytorch", self.ckpt, ROWS, "cpu", True, True))))
        with mock.patch.object(scoring, "SOURCES", scoring.SOURCES[1:]):
            keys.append(score_key("pytorch", self.ckpt, ROWS, "cpu", True, True))
        self.assertEqual(len({json.dumps(key, sort_keys=True) for key in keys}), len(keys))

    def test_a_damaged_entry_and_a_failed_run_are_not_reused(self):
        def fail():
            raise RuntimeError("scoring failed")
        with self.assertRaises(RuntimeError):
            cached(self.cache, {"k": 1}, fail)
        self.assertEqual(cached(self.cache, {"k": 1}, lambda: [1.5]), [1.5])
        entry, = self.cache.glob("*.json")
        entry.write_text('{"key": {"k"', encoding="utf-8")
        self.assertEqual(cached(self.cache, {"k": 1}, lambda: [2.5]), [2.5])
        self.assertEqual(cached(self.cache, {"k": 1}, fail), [2.5])


if __name__ == "__main__":
    unittest.main()
