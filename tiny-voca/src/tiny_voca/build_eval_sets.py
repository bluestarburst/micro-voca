"""Lock held-out eval sentence lists from annotation manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def pick_balanced(rows: list[dict], per_voice: int, seed: int = 0) -> list[dict]:
    import random

    rng = random.Random(seed)
    by_voice: dict[str, list] = {}
    for row in rows:
        by_voice.setdefault(row["speaker"], []).append(row)
    picked = []
    for voice, items in sorted(by_voice.items()):
        items = sorted(items, key=lambda r: (r["frames"], r["id"]))
        # Spread across length distribution
        if len(items) <= per_voice:
            chosen = items
        else:
            idxs = [int(q * (len(items) - 1)) for q in [i / (per_voice - 1) for i in range(per_voice)]]
            chosen = [items[i] for i in idxs]
        rng.shuffle(chosen)
        picked.extend(chosen)
    return picked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("eval_sets"))
    parser.add_argument("--test-per-voice", type=int, default=100)
    parser.add_argument("--val-per-voice", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    test_rows = [json.loads(l) for l in args.test_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in args.val_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    test = pick_balanced(test_rows, args.test_per_voice, seed=args.seed)
    val = pick_balanced(val_rows, args.val_per_voice, seed=args.seed + 1)

    def write(path: Path, rows: list[dict]):
        slim = [{"id": r["id"], "voice": r["speaker"], "text": r["text"], "frames": r["frames"]} for r in rows]
        path.write_text("\n".join(json.dumps(x) for x in slim) + "\n", encoding="utf-8")
        print(f"{path}: {len(slim)} rows")

    write(args.out_dir / "test_200.jsonl", test)
    write(args.out_dir / "val_50.jsonl", val)


if __name__ == "__main__":
    main()
