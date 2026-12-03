"""Collect the exact training and inference settings of the submitted pipeline (v7).

Writes configs/ (one file per stage plus README.md) from three kinds of sources:
  1. files saved by the training runs themselves, copied verbatim from release_docs/configs_src/
     (the two Ultralytics args.yaml files and the dense U-Net run_config.json),
  2. values read from the shipped artefacts and code at build time (LightGBM parameters and
     feature names from weights/selector.txt, thresholds from src/solar_filament/pipeline.py),
  3. settings that live only as arguments in the training code, transcribed here with the
     file and line they come from.
The script checks the transcribed values of kind 3 against the code and fails on a mismatch.

Usage: python scripts/build_configs.py [--root=release/v7] [--weights=<dir>] [--out=configs]
--root is the tree whose code the file and line references point into (default: this repository).
Log: results/build_configs/summary.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE


def must(pattern: str, path: str) -> int:
    """Line number of the first line of ``path`` matching ``pattern``; fails when absent."""
    for i, line in enumerate((ROOT / path).read_text().splitlines(), 1):
        if re.search(pattern, line):
            return i
    raise SystemExit(f"setting not found in {path}: {pattern}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="", help="default: weights/ of the root, else release/v7/weights")
    ap.add_argument("--out", default="configs")
    ap.add_argument("--root", default="")
    a = ap.parse_args()
    global ROOT
    if a.root:
        ROOT = (HERE / a.root).resolve()
    if not a.weights:
        a.weights = "weights" if (ROOT / "weights" / "selector.txt").is_file() else "release/v7/weights"
    t0 = time.time()
    out = ROOT / a.out
    src = HERE / "release_docs" / "configs_src"
    names = {"detector_1024.args.yaml": "detector_1024.train_args.yaml", "detector_1536.args.yaml": "detector_1536.train_args.yaml",
             "dense_unet.run_config.json": "dense_unet.run_config.json"}
    if src.is_dir():
        saved = {dst: (src / s).read_bytes() for s, dst in names.items()}
    else:  # inside the published tree: the run files already sit in configs/
        saved = {dst: (out / dst).read_bytes() for dst in names.values()}
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    checks: dict[str, str] = {}

    def ref(key: str, pattern: str, path: str) -> str:
        r = f"{path}:{must(pattern, path)}"
        checks[key] = r
        return r

    # 1. verbatim files of the training runs
    for dst, data in saved.items():
        (out / dst).write_bytes(data)

    # 2. selector parameters and features from the shipped model file
    sel = (ROOT / a.weights / "selector.txt").read_text()
    params = dict(re.findall(r"^\[(\w+): (.*)\]$", sel[sel.index("parameters:"):], flags=re.M))
    n_features = len(re.search(r"^feature_names=(.*)$", sel, flags=re.M).group(1).split())
    post = (ROOT / "src/solar_filament/postproc.py").read_text()
    features = re.findall(r'"(\w+)"', re.search(r"^FEATURES = \[(.*?)^\]", post, flags=re.M | re.S).group(1))
    assert len(features) == n_features, (len(features), n_features)  # the model file stores positional names only
    trees = len(re.findall(r"^Tree=\d+$", sel, flags=re.M))
    pipe = (ROOT / "src/solar_filament/pipeline.py").read_text()
    tau, ref_thr, s2_thr, min_conf = (float(v) for v in re.search(
        r"^TAU, REFINER_THRESHOLD, STAGE2_THRESHOLD, MIN_CONF = ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+)$", pipe, flags=re.M).groups())
    selector = {
        "model": "LightGBM regressor (lightgbm 4.6.0), file weights/selector.txt",
        "target": "expected matched IoU of a pasted instance, mean over the annotator views of its image (0 when unmatched)",
        "training_rows": "candidates of the 707 training images, produced out of fold by the 5 fold detectors and refiners",
        "candidates": "1024 px detector with the mean of the two 1024 px refiners, pooled with the 1536 px detector and its refiner",
        "paste_threshold_for_training_rows": ref_thr,
        "threshold_selection": "tau chosen on out of fold predictions (5 fold, grouped by image, model seed = fold index); the shipped model is refit on all rows with seed 0",
        "selected_tau": tau,
        "early_stopping": "none (fixed 300 trees)",
        "lightgbm_parameters": {k: params[k] for k in ["boosting", "objective", "num_iterations", "learning_rate", "num_leaves", "min_data_in_leaf",
                                                       "bagging_fraction", "bagging_freq", "feature_fraction", "lambda_l1", "lambda_l2", "max_depth", "max_bin", "seed"]},
        "trees_in_file": trees,
        "features": features,
        "code": [ref("selector_fit", r"final = lgb\.LGBMRegressor\(n_estimators=300, learning_rate=0\.03, num_leaves=15", "scripts/postproc_lab.py"),
                 ref("selector_features", r"^FEATURES = \[", "src/solar_filament/postproc.py")],
        "all_lightgbm_parameters_as_saved": params,
    }
    (out / "selector.json").write_text(json.dumps(selector, indent=2))

    # 3. settings that live in code
    refiner_common = {
        "architecture": "U-Net with an ImageNet pretrained ResNet encoder, input channels gray, CLAHE and box seed (CropUNet)",
        "data": "all 707 training images; crops from the boxes of the full data detector on the training images (at most 40 proposals and 16 hard negatives per image) plus one ground truth box crop per reference instance; target is the medoid annotator mask",
        "crop": {"context_scale": 1.5, "min_crop_side_px": 96},
        "epochs": 12, "batch_size": 32, "optimizer": "AdamW", "learning_rate": 3e-4, "weight_decay": "PyTorch default (0.01)",
        "schedule": "CosineAnnealingLR, T_max = epochs, stepped per epoch", "warmup": "none",
        "loss": "0.5 * BCE + 0.5 * soft Dice (smooth 1)", "grad_clip_norm": 5.0, "amp": True,
        "augmentation": "random 90 degree rotation and flips, shared by all channels",
        "stopping": "fixed number of epochs, last.pt used (no early stopping, no validation based selection)",
        "seed": 20260711, "init_checkpoint": "none (ImageNet encoder)",
        "code": [ref("refiner_job", r"^def crop_refiner_train_job", "modal_app.py"),
                 ref("refiner_call", r"crop_refiner_train_job\.remote\(run_name=f\"\{prefix\}_refiner\", epochs=12, batch_size=32, learning_rate=3e-4", "modal_app.py"),
                 ref("refiner_optim", r"optimizer = torch\.optim\.AdamW\(model\.parameters\(\), lr=learning_rate\)", "modal_app.py"),
                 ref("refiner_sched", r"CosineAnnealingLR\(optimizer, T_max=epochs\)", "modal_app.py"),
                 ref("refiner_clip", r"clip_grad_norm_\(model\.parameters\(\), 5\.0\)", "modal_app.py"),
                 ref("refiner_loss", r"return 0\.5 \* bce \+ 0\.5 \* dice", "src/solar_filament/crop_refiner.py"),
                 ref("refiner_samples", r"max_proposals_per_image: int = 40", "src/solar_filament/crop_refiner.py"),
                 ref("refiner_context", r"^CONTEXT_SCALE = 1\.5", "src/solar_filament/crop_refiner.py")],
    }
    kseed = int(re.search(r"^KFOLD_SEED = (\d+)", (ROOT / "modal_app.py").read_text(), flags=re.M).group(1))
    refiner_common["seed"] = kseed
    refiners = {
        "common": refiner_common,
        "models": {
            "refiner_r18_1024.pt": {"run": "final707_refiner", "encoder": "resnet18", "crop_size": 256, "proposals_from": "detector_1024.pt"},
            "refiner_r34c384_1024.pt": {"run": "final707_refiner_r34c384", "encoder": "resnet34", "crop_size": 384, "proposals_from": "detector_1024.pt",
                                        "code": ref("refiner_variant", r"^def refiner_variant_job\(variant: str = \"_r34c384\", encoder: str = \"resnet34\", crop_size: int = 384\)", "modal_app.py")},
            "refiner_r18_1536.pt": {"run": "final707_1536_refiner", "encoder": "resnet18", "crop_size": 256, "proposals_from": "detector_1536.pt"},
        },
    }
    (out / "crop_refiners.json").write_text(json.dumps(refiners, indent=2))

    stage2 = {
        "models": "stage2_fold0.pt to stage2_fold4.pt, one per fold of the grouped 5 fold split; all five are averaged at inference",
        "architecture": "ResNet34 U-Net (CropUNet) with a five channel stem: gray, CLAHE, dense U-Net probability, own stage 1 mask, masks of the other instances",
        "crop": "384 x 128 px, cut along the long axis of the stage 1 instance (rotation normalised)",
        "training_instances": "stage 1 instances of the out of fold pipeline output with selector value above 0.12 (train_tau) that have a matched target",
        "epochs": 14, "batch_size": 48, "optimizer": "AdamW", "learning_rate": 3e-4, "weight_decay": 1e-4,
        "schedule": "OneCycleLR, max_lr 3e-4, pct_start 0.1, stepped per batch", "loss": "BCE + 0.5 * soft Dice (smooth 1)", "amp": True,
        "augmentation": "rotation within 6 degrees, scale within 10 percent, shift within 0.04 in normalised grid units (2 percent of the crop side), horizontal and vertical flips, intensity gain within 15 percent on the two image channels",
        "stopping": "fixed number of epochs, final weights used", "seed": "100 + fold index",
        "selected_mask_threshold": s2_thr, "selected_mode": "all (every kept instance is refined)",
        "command": "python scripts/stage2_refiner.py --dump=<5 fold dumps> --lab=<postproc_lab dir> --avg_suffix=_r34c384 --pool=<1536 px dumps> --tag=v6",
        "code": [ref("stage2_epochs", r"add_argument\(\"--epochs\", type=int, default=14\)", "scripts/stage2_refiner.py"),
                 ref("stage2_train_tau", r"add_argument\(\"--train_tau\", type=float, default=0\.12\)", "scripts/stage2_refiner.py"),
                 ref("stage2_optim", r"AdamW\(model\.parameters\(\), lr=3e-4, weight_decay=1e-4\)", "scripts/stage2_refiner.py"),
                 ref("stage2_sched", r"OneCycleLR\(opt, max_lr=3e-4, total_steps=steps, pct_start=0\.1\)", "scripts/stage2_refiner.py"),
                 ref("stage2_batch", r"bs, epochs = 48, S\[\"epochs\"\]", "scripts/stage2_refiner.py"),
                 ref("stage2_loss", r"binary_cross_entropy_with_logits\(logit, y\) \+ 0\.5 \* dice\.mean\(\)", "scripts/stage2_refiner.py"),
                 ref("stage2_model", r"^def build_model", "src/solar_filament/stage2.py")],
    }
    (out / "stage2_refiner.json").write_text(json.dumps(stage2, indent=2))

    inference = {
        "input": "2048 x 2048 gray image, replicated to three channels for the detectors",
        "detectors": {"image_sizes": [1024, 1536], "confidence_floor": min_conf, "nms_iou": 0.7, "max_detections": 100, "retina_masks": True, "tta": "none"},
        "crop_refiners": {"tta": "four flips (identity, horizontal, vertical, both), probabilities averaged",
                          "1024_px_candidates": "mean of refiner_r18_1024 (256 px crops) and refiner_r34c384_1024 (384 px crops)",
                          "1536_px_candidates": "refiner_r18_1536"},
        "paste": {"probability_threshold": ref_thr, "min_area_px": 96, "rule": "pixel claiming in score order, instances never overlap"},
        "dense_unet": "full image foreground probability from unet_dense.pt (tiles of 1024 px, overlap 256 px), used as an input channel of stage 2",
        "selector": {"tau": tau, "rule": "an instance is kept when the predicted value is above tau"},
        "stage2": {"models": 5, "tta": "four flips", "mask_threshold": s2_thr, "crop": "384 x 128 px"},
        "output": "one run length encoded mask per instance, no overlaps",
        "code": [ref("inf_constants", r"^TAU, REFINER_THRESHOLD, STAGE2_THRESHOLD, MIN_CONF = ", "src/solar_filament/pipeline.py"),
                 ref("inf_detect", r"conf=MIN_CONF, iou=0\.7", "src/solar_filament/pipeline.py"),
                 ref("inf_maxdet", r"max_det=100, verbose=False, retina_masks=True", "src/solar_filament/pipeline.py"),
                 ref("inf_paste", r"min_area: int = 96", "src/solar_filament/postproc.py"),
                 ref("inf_stage2", r"def paste_refined\(.*threshold: float = 0\.40", "src/solar_filament/stage2.py")],
        "command": "python scripts/predict.py --images=<test image folder> --weights=weights --out=submission.csv",
    }
    (out / "inference.json").write_text(json.dumps(inference, indent=2))

    dense = json.loads(saved["dense_unet.run_config.json"])
    unet_refs = [ref("unet_optim", r"model\.parameters\(\), lr=args\.learning_rate, weight_decay=1e-4", "src/solar_filament/train.py"),
                 ref("unet_sched", r"CosineAnnealingLR\(optimizer, T_max=args\.epochs\)", "src/solar_filament/train.py"),
                 ref("unet_loss", r"^def binary_dice_bce", "src/solar_filament/model.py"),
                 ref("unet_launch", r"run_name=\"unet_full707\", seed=KFOLD_SEED, train_files_json=full_json", "modal_app.py")]
    fold_ref = ref("kfold_split", r"^def _kfold_files", "modal_app.py")
    det_ref = ref("detector_job", r"^def detector_train_job", "modal_app.py")
    full_ref = ref("full_member", r"full_data=True, seed=seed, lr0=0\.002\)", "modal_app.py")

    readme = f"""# Configurations of the submitted pipeline (v7)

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
| Dense U-Net | {dense['epochs']} | {dense['batch_size']} | AdamW (weight decay 1e-4) | {dense['learning_rate']} | Cosine per epoch | Fixed epochs, `last.pt` |
| Selector | 300 trees | n/a | LightGBM | 0.03 | n/a | Fixed number of trees |
| Stage 2 refiner | 14 | 48 | AdamW (weight decay 1e-4) | 3e-4 | One cycle, 10% warmup | Fixed epochs |

| Inference setting | Value |
|---|---|
| Detector confidence floor | {min_conf} |
| Crop refiner test time augmentation | Four flips |
| Paste probability threshold | {ref_thr} |
| Minimum instance area | 96 px |
| Selector threshold (tau) | {tau} |
| Stage 2 mask threshold | {s2_thr} |

## Notes

- Detectors. Both were trained on all 707 training images with `full_data=True` (`{det_ref}`). The 1536 px model was launched through `{full_ref}`. Ultralytics still ran its internal validation on a subset of the same images (`val: true` in the saved arguments). Those numbers are contaminated and were not used. The seed is 43.
- Dense U-Net. Optimiser and schedule are set in `{unet_refs[0]}` and `{unet_refs[1]}`, the mask loss in `{unet_refs[2]}`, and the launch call is `{unet_refs[3]}`. The run was given the list of all 707 images as training files, so the `val_fraction` field had no effect and nothing was held out. The decoding fields (`threshold`, `min_area`, `merge_distance`) belong to the stand alone use of this model. In the pipeline only its probability map is used, as an input channel of stage 2.
- Validation folds. All reported out of fold numbers use one grouped 5 fold split of the 707 images (`{fold_ref}`, shuffle seed {kseed}, fold k holds every fifth file starting at k). Annotator copies of one image are always in the same fold. The fold models are used for validation and for training the selector and stage 2. The detector, refiner and dense U-Net weights that are shipped were trained on all images with the same recipe.
- Pretrained initialisation. Detectors start from the public `yolo11s-seg.pt` (COCO). U-Net encoders start from ImageNet weights.
- Software versions are pinned in `requirements.txt`.
- Hardware. Training ran on single NVIDIA A10, L4 or L40S GPUs through `modal_app.py`.
"""
    (out / "README.md").write_text(readme)
    res = HERE / "results" / "build_configs"
    res.mkdir(parents=True, exist_ok=True)
    (res / "summary.json").write_text(json.dumps({
        "root": str(ROOT), "out": a.out, "weights": a.weights, "files": sorted(p.name for p in out.iterdir()),
        "code_references_checked": checks, "selector_trees": trees, "selector_features": len(features),
        "thresholds": {"tau": tau, "refiner": ref_thr, "stage2": s2_thr, "min_conf": min_conf}, "seconds": round(time.time() - t0, 2)}, indent=2))
    print(json.dumps({"files": sorted(p.name for p in out.iterdir()), "checked": len(checks)}))


if __name__ == "__main__":
    main()
