# Changes from upstream

This folder is a modified copy of [n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca)
at commit `8ecb8f250ef9a7fea00a885662b80053e9de81ed`, by Muhammed Nazeem, used under the
Apache License 2.0 (see [LICENSE](LICENSE)). It holds the training code behind micro-voca.

Datasets, model weights, run outputs and evaluation sentence lists are not included.

## Modified files

- `.gitignore`
- `src/tiny_voca/config.py`
- `src/tiny_voca/infer.py`
- `src/tiny_voca/model.py`
- `src/tiny_voca/prepare.py`
- `src/tiny_voca/train.py`
- `tests/test_model.py`

## Added files

- `scripts/diagnose_vocos_failure.py`
- `scripts/export_onnx_static.py`
- `scripts/make_fig6_and_eargate.py`
- `scripts/run_phase2_overnight.ps1`
- `scripts/run_phase3_controls.ps1`
- `scripts/run_pipeline.ps1`
- `scripts/watch_phase2_readout.py`
- `scripts/watch_phase3_chain.py`
- `src/tiny_voca/aligned.py`
- `src/tiny_voca/audio_index.py`
- `src/tiny_voca/build_eval_sets.py`
- `src/tiny_voca/build_smoke_features.py`
- `src/tiny_voca/convnext.py`
- `src/tiny_voca/distill.py`
- `src/tiny_voca/dump_vocoder_pairs.py`
- `src/tiny_voca/eval_vocoder.py`
- `src/tiny_voca/export_vocoder.py`
- `src/tiny_voca/gate0_convnext.py`
- `src/tiny_voca/make_ab_demo.py`
- `src/tiny_voca/make_figures.py`
- `src/tiny_voca/metrics_logger.py`
- `src/tiny_voca/phase2_morning_readout.py`
- `src/tiny_voca/phase2_test200_gate.py`
- `src/tiny_voca/phase3_readout.py`
- `src/tiny_voca/phase4_final.py`
- `src/tiny_voca/prepare_from_wavs.py`
- `src/tiny_voca/runlock.py`
- `tests/test_runlock.py`
- `src/tiny_voca/smoke_vocos_recipe.py`
- `src/tiny_voca/scoring.py`
- `tests/test_scoring.py`
- `src/tiny_voca/train_vocoder.py`
- `tests/test_train_vocoder.py`
- `src/tiny_voca/verify_pairs.py`
