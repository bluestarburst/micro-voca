# Phase 3: matched-step controls (no teacher distill), then a compact readout.
# Row A: convnext_small scratch  — isolates distillation gain vs Phase 2
# Row B: small_transformer scratch — isolates ConvNeXt vs matched-size Transformer
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

$env:DIZIONE_DATA = (Resolve-Path "weights\phonemizer").Path
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"

$python = ".\.venv\Scripts\python.exe"
$annTrain = "data\annotations_local\train.jsonl"
$annVal = "data\annotations_local\validation.jsonl"
$common = @(
  "--train", $annTrain,
  "--validation", $annVal,
  "--frontend", "own",
  "--steps", "104737",
  "--gan-start", "8000",
  "--gan-ramp", "3000",
  "--keep-every", "10000",
  "--save-every", "1000",
  "--log-every", "50",
  "--validation-size", "64",
  "--freerun-val", "eval_sets\val_50.jsonl",
  "--utmos-every", "10000",
  "--utmos-min-at-40k", "3.6",
  "--tensorboard",
  "--max-seconds", "43200",
  "--device", "cuda",
  "--batch-frames", "9000",
  "--max-batch", "32",
  "--seed", "20261113"
)

function Invoke-Control($arch, $out) {
  $resume = @()
  if ((Test-Path "$out\last.pt") -and -not (Test-Path "$out\DONE")) {
    $resume = @("--resume", "$out\last.pt")
    Write-Host "Resuming $arch from $out\last.pt"
  } elseif (Test-Path "$out\DONE") {
    Write-Host "Skipping $arch (DONE marker present)"
    return
  } elseif (Test-Path $out) {
    # Fresh run into existing empty-ish dir: clear blockers except logs
    Get-ChildItem $out -ErrorAction SilentlyContinue | Where-Object {
      $_.Extension -notin @(".log", ".err") -and $_.Name -ne "tb"
    } | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
  }
  New-Item -ItemType Directory -Force -Path $out | Out-Null
  Write-Host "=== Starting $arch -> $out ==="
  & $python -u -m tiny_voca.train --output $out --arch $arch @common @resume
  if ($LASTEXITCODE -ne 0) { throw "Training $arch failed with exit $LASTEXITCODE" }
  "ok $(Get-Date -Format o)" | Set-Content "$out\DONE"
}

Invoke-Control "convnext_small" "runs\convnext_scratch_104k"
Invoke-Control "small_transformer" "runs\small_transformer_104k"

Write-Host "=== Phase 3 morning-style readout ==="
& $python -u -m tiny_voca.phase3_readout
Write-Host "Phase 3 complete."
