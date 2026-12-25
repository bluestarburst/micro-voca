# Phase 2 overnight: convnext_small + teacher distill (104,737 steps), then morning readout.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

$env:DIZIONE_DATA = (Resolve-Path "weights\phonemizer").Path
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"

$annTrain = "data\annotations_local\train.jsonl"
$annVal = "data\annotations_local\validation.jsonl"
$out = "runs\convnext_distill_104k"
$python = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $annTrain)) {
  Write-Error "Missing $annTrain — run: python -m tiny_voca.prepare_from_wavs --workers 20 --resume"
}

if (Test-Path $out) {
  if (-not (Test-Path "$out\last.pt")) {
    Remove-Item -Recurse -Force $out
  }
}

$resumeArgs = @()
if (Test-Path "$out\last.pt") {
  $resumeArgs = @("--resume", "$out\last.pt")
  Write-Host "Resuming from $out\last.pt"
}

& $python -m tiny_voca.train `
  --train $annTrain `
  --validation $annVal `
  --output $out `
  --arch convnext_small `
  --teacher-ckpt weights\tiny-voca.pt `
  --distill-weight 1.0 `
  --frontend own `
  --steps 104737 `
  --gan-start 8000 `
  --gan-ramp 3000 `
  --keep-every 10000 `
  --save-every 1000 `
  --log-every 50 `
  --validation-size 64 `
  --freerun-val eval_sets\val_50.jsonl `
  --utmos-every 10000 `
  --utmos-min-at-40k 3.6 `
  --tensorboard `
  --wandb `
  --wandb-project convnext-voca `
  --max-seconds 43200 `
  --device cuda `
  @resumeArgs

if ($LASTEXITCODE -ne 0) {
  Write-Error "Training exited with code $LASTEXITCODE"
}

& $python -m tiny_voca.phase2_morning_readout `
  --run $out `
  --baseline weights\tiny-voca.pt `
  --freerun-val eval_sets\val_50.jsonl `
  --output ..\outputs\ConvNeXt-Voca\PHASE2_READOUT.md `
  --ab-dir ..\outputs\ConvNeXt-Voca\ab_phase2 `
  --device cuda `
  --frontend own

Write-Host "Phase 2 complete. Readout at outputs/ConvNeXt-Voca/PHASE2_READOUT.md"
