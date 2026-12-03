# Configurations of the submitted pipeline (v7)

Exact training and inference settings, one file per stage. Every model was trained for a fixed number of epochs and the last checkpoint was kept. No early stopping and no validation based checkpoint selection was used for the shipped weights.

This folder is written by `scripts/build_configs.py`. Files marked "saved by the run" are verbatim copies of what the training job wrote. The other files are read from the shipped model files and from the code at build time, and the script fails if a quoted setting is no longer present in the code.

| Stage | Weight files | Configuration | Source of the values |
|---|---|---|---|
| Detector, 1024 px (YOLO11s segmentation) | `detector_1024.pt` | [detector_1024.train_args.yaml](detector_1024.train_args.yaml) | Saved by the run (Ultralytics `args.yaml`, run `full707_yolo11s_s43_lr002`) |
| Detector, 1536 px (YOLO11s segmentation) | `detector_1536.pt` | [detector_1536.train_args.yaml](detector_1536.train_args.yaml) | Saved by the run (Ultralytics `args.yaml`, run `final707_1536_det`) |
| Crop refiners (three U-Nets) | `refiner_r18_1024.pt`, `refiner_r34c384_1024.pt`, `refiner_r18_1536.pt` | [crop_refiners.json](crop_refiners.json) | Code, with file and line |
| Dense U-Net | `unet_dense.pt` | [dense_unet.run_config.json](dense_unet.run_config.json) | Saved by the run (run `unet_full707`) |
| Instance selector (LightGBM) | `selector.txt` | [selector.json](selector.json) | Parameters read from the model file, feature names from the code |
| Stage 2 refiner (five folds) | `stage2_fold0.pt` to `stage2_fold4.pt` | [stage2_refiner.json](stage2_refiner.json) | Code, with file and line |
| Inference | all | [inference.json](inference.json) | Constants read from `src/solar_filament/pipeline.py` |

## Summary

| Stage | Epochs | Batch | Optimiser | Learning rate | Schedule | Stopping |
|---|---|---|---|---|---|---|
| Detector 1024 px | 60 | 8 | AdamW | 0.002 (final factor 0.01) | Cosine, 3 warmup epochs | Fixed epochs, `last.pt` |
| Detector 1536 px | 60 | 4 | AdamW | 0.002 (final factor 0.01) | Cosine, 3 warmup epochs | Fixed epochs, `last.pt` |
| Crop refiners | 12 | 32 | AdamW | 3e-4 | Cosine per epoch | Fixed epochs, `last.pt` |
| Dense U-Net | 20 | 4 | AdamW (weight decay 1e-4) | 0.0003 | Cosine per epoch | Fixed epochs, `last.pt` |
| Selector | 300 trees | n/a | LightGBM | 0.03 | n/a | Fixed number of trees |
| Stage 2 refiner | 14 | 48 | AdamW (weight decay 1e-4) | 3e-4 | One cycle, 10% warmup | Fixed epochs |

| Inference setting | Value |
|---|---|
| Detector confidence floor | 0.05 |
| Crop refiner test time augmentation | Four flips |
| Paste probability threshold | 0.65 |
| Minimum instance area | 96 px |
| Selector threshold (tau) | 0.24 |
| Stage 2 mask threshold | 0.4 |

## Notes

- Detectors. Both were trained on all 707 training images with `full_data=True` (`modal_app.py:624`). The 1536 px model was launched through `modal_app.py:3469`. Ultralytics still ran its internal validation on a subset of the same images (`val: true` in the saved arguments). Those numbers are contaminated and were not used. The seed is 43.
- Dense U-Net. Optimiser and schedule are set in `src/solar_filament/train.py:232` and `src/solar_filament/train.py:234`, the mask loss in `src/solar_filament/model.py:137`, and the launch call is `modal_app.py:3527`. The run was given the list of all 707 images as training files, so the `val_fraction` field had no effect and nothing was held out. The decoding fields (`threshold`, `min_area`, `merge_distance`) belong to the stand alone use of this model. In the pipeline only its probability map is used, as an input channel of stage 2.
- Validation folds. All reported out of fold numbers use one grouped 5 fold split of the 707 images (`modal_app.py:3074`, shuffle seed 7, fold k holds every fifth file starting at k). Annotator copies of one image are always in the same fold. The fold models are used for validation and for training the selector and stage 2. The detector, refiner and dense U-Net weights that are shipped were trained on all images with the same recipe.
- Pretrained initialisation. Detectors start from the public `yolo11s-seg.pt` (COCO). U-Net encoders start from ImageNet weights.
- Software versions are pinned in `requirements.txt`.

## Training logs

The per-epoch logs written by the training runs are in `results/training_logs/`. They show the number of epochs each run completed and the learning rate at every epoch.

| Weight file | Log | What it shows |
|---|---|---|
| `detector_1024.pt` | `results/training_logs/full707_yolo11s_s43_lr002.results.csv` | 60 epochs, losses and learning rates per epoch (Ultralytics `results.csv`) |
| `detector_1536.pt` | `results/training_logs/final707_1536_det.results.csv` | 60 epochs, same format |
| `refiner_r18_1024.pt` | `results/training_logs/final707_refiner.training_metrics.jsonl` | 12 epochs, training loss and learning rate |
| `refiner_r34c384_1024.pt` | `results/training_logs/final707_refiner_r34c384.training_metrics.jsonl` | 12 epochs, training loss and learning rate |
| `refiner_r18_1536.pt` | `results/training_logs/final707_1536_refiner.training_metrics.jsonl` | 12 epochs, training loss and learning rate |
| `unet_dense.pt` | `results/training_logs/unet_full707.metrics.jsonl` | 20 epochs, mask loss and learning rate (spine and instance losses are zero for this architecture) |
| `stage2_fold0.pt` to `stage2_fold4.pt` | `results/stage2_refiner/v6/train_log.csv` | 14 epochs for each of the 5 folds |

## How to rebuild and check this folder

```bash
python scripts/build_configs.py
```

The script needs only the Python standard library. It rewrites every file in this folder from the saved run files, `weights/selector.txt` and the code, and stops with an error if one of the quoted settings is no longer found in the code. Running it on a fresh clone must leave this folder unchanged (`git status configs` shows nothing).

Three independent checks of the values that were transcribed from code:

- The crop refiner checkpoints store their own metadata. `torch.load("weights/refiner_r34c384_1024.pt", weights_only=False)` returns a dict with `epoch` 12, `seed` 7, `encoder` and `crop_size`. The 1024 px ResNet18 checkpoint was written before the last two fields were added and stores `epoch` and `seed` only.
- The refiner logs listed above show a learning rate of 2.9489e-4 after the first epoch, which is the cosine schedule from 3e-4 over 12 epochs.
- The inference settings are exercised by `scripts/predict.py`. The clean-environment rerun in `results/verify_release/v7/` reproduced all 1,214 submitted instances with them.

## How to retrain

Every training stage is a job in `modal_app.py` or a script. The jobs take their settings as function arguments, and the values used are the ones in this folder.

| Stage | Entry point |
|---|---|
| Detectors on all images | `detector_train_job` with `full_data=True` (`modal_app.py:624`) |
| Crop refiners on all images | `final_model_job` (`modal_app.py:3442`) and `refiner_variant_job` (`modal_app.py:3541`) |
| Dense U-Net on all images and its out of fold maps | `unet_family_job` (`modal_app.py:3506`) |
| 5 fold detectors, refiners and candidate dumps | `kfold_all_job` (`modal_app.py:3171`) |
| Selector | `scripts/postproc_lab.py` (`scripts/postproc_lab.py:296`) |
| Stage 2 | `scripts/stage2_refiner.py` (`scripts/stage2_refiner.py:178`) |
| Collect the shipped weight files from the runs | `scripts/collect_weights.py` |

GPU training is not bit-for-bit deterministic (`deterministic: false` for the detectors, mixed precision everywhere), so retraining gives weights that differ slightly from the shipped ones. The shipped weights reproduce the submission exactly as described above.
- Hardware. Training ran on single NVIDIA A10, L4 or L40S GPUs through `modal_app.py`.
