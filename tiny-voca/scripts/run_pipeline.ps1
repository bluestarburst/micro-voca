# Convenience pipeline for small-voca Vocos postfilter (Windows / uv venv)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..
$env:DIZIONE_DATA = "weights/phonemizer"
$env:TINY_VOCA_FRONTEND = "own"
$py = ".\.venv\Scripts\python.exe"

& $py -m tiny_voca.build_eval_sets `
  --test-manifest data/hf-dataset/annotations/v4/test.jsonl `
  --val-manifest data/hf-dataset/annotations/v4/validation.jsonl `
  --out-dir eval_sets

& $py -m tiny_voca.dump_vocoder_pairs `
  --checkpoint weights/tiny-voca.pt `
  --manifest data/hf-dataset/annotations/v4/validation.jsonl `
  --parquet-roots data/hf-dataset/data data/hf-dataset/batch2/data `
  --index data/audio_index.json `
  --out-dir data/vocoder_pairs/validation `
  --device cuda

& $py -m tiny_voca.verify_pairs --pairs data/vocoder_pairs/validation/pairs.jsonl
