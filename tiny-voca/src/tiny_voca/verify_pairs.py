"""Gate 2: check timing alignment of dumped (dsp, gt) pairs."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf


def lag_samples(a: np.ndarray, b: np.ndarray, max_lag: int = 512) -> int:
    a = a - a.mean()
    b = b - b.mean()
    corr = np.correlate(a, b, mode="full")
    mid = len(a) - 1
    window = corr[mid - max_lag : mid + max_lag + 1]
    return int(window.argmax() - max_lag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--max-lag", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.pairs.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(args.seed)
    sample = rows if len(rows) <= args.n else rng.sample(rows, args.n)
    lags = []
    for row in sample:
        dsp, sr1 = sf.read(row["dsp_wav"], dtype="float32")
        gt, sr2 = sf.read(row["gt_wav"], dtype="float32")
        assert sr1 == sr2 == 24000
        n = min(len(dsp), len(gt), 24000 * 4)
        lags.append(lag_samples(dsp[:n], gt[:n], max_lag=args.max_lag))
    med = int(np.median(lags))
    report = {
        "n": len(lags),
        "median_lag": med,
        "mean_lag": float(np.mean(lags)),
        "max_abs_lag": int(np.max(np.abs(lags))),
        "lags_head": lags[:10],
    }
    print(json.dumps(report, indent=2))
    if abs(med) > 256:
        raise SystemExit("FAIL: median lag > 1 hop (256 samples) — fix dump before training")
    print("PASS")


if __name__ == "__main__":
    main()
