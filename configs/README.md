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

- Detectors. Both were trained on all 707 training images with `full_data=True` (`modal_app.py:617`). The 1536 px model was launched through `modal_app.py:3452`. Ultralytics still ran its internal validation on a subset of the same images (`val: true` in the saved arguments). Those numbers are contaminated and were not used. The seed is 43.
- Dense U-Net. Optimiser and schedule are set in `src/solar_filament/train.py:232` and `src/solar_filament/train.py:234`, the mask loss in `src/solar_filament/model.py:137`, and the launch call is `modal_app.py:3510`. The run was given the list of all 707 images as training files, so the `val_fraction` field had no effect and nothing was held out. The decoding fields (`threshold`, `min_area`, `merge_distance`) belong to the stand alone use of this model. In the pipeline only its probability map is used, as an input channel of stage 2.
- Validation folds. All reported out of fold numbers use one grouped 5 fold split of the 707 images (`modal_app.py:3057`, shuffle seed 7, fold k holds every fifth file starting at k). Annotator copies of one image are always in the same fold. The fold models are used for validation and for training the selector and stage 2. The detector, refiner and dense U-Net weights that are shipped were trained on all images with the same recipe.
- Pretrained initialisation. Detectors start from the public `yolo11s-seg.pt` (COCO). U-Net encoders start from ImageNet weights.
- Software versions are pinned in `requirements.txt`.
- Hardware. Training ran on single NVIDIA A10, L4 or L40S GPUs through `modal_app.py`.
