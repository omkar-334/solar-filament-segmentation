# Solar filament instance segmentation (version 7)

Solution to the Solar Filament Segmentation Challenge 2026 (MAGFiLO, GONG H-alpha full-disk images). Out-of-fold Panoptic Quality 0.4626 on the 707 training images, 0.41 on the public leaderboard.

| Item | Where |
|---|---|
| Technical report | `report/report.pdf` (source in `report/`) |
| Notebook with the entire pipeline | `notebooks/solar_filament_pipeline.ipynb` |
| Model weights | https://huggingface.co/omkar334/solar-filament-segmentation (twelve files, 1.4 GB; `python scripts/download_weights.py` fetches them into `weights/`; hashes in `weights/MANIFEST.json`) |
| File submitted to Kaggle | `submission.csv` |
| Packages and versions | `requirements.txt` |
| Inference code | `src/solar_filament/pipeline.py` (`FilamentPipeline`) |
| Training and experiment code | `modal_app.py`, `scripts/` |
| Exact training and inference settings, one file per stage | `configs/` (start at `configs/README.md`) |
| Everything that was tried, with numbers and logs | `experiments/` (start at `experiments/README.md`) |

## Reproduce the predictions

```bash
git clone https://github.com/omkar-334/solar-filament-segmentation.git && cd solar-filament-segmentation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_weights.py     # twelve files, 1.4 GB, from the Hugging Face Hub, no login
jupyter nbconvert --to notebook --execute --inplace notebooks/solar_filament_pipeline.ipynb
```

The notebook loads the weights from `weights/` (and runs the download itself if they are missing), runs every stage on three test images stored in `demo_images/`, compares the result with `submission.csv` and shows the validation statistics. No training is needed and no file outside this repository is needed for that.

For the full test set, put the competition data in `MAGFiLO_1.0_Kaggle_2026/` and run:

```bash
python scripts/predict.py --images=MAGFiLO_1.0_Kaggle_2026/test/test_images --weights=weights --out=submission_repro.csv --compare=submission.csv --tag=repro
```

This writes the CSV and a comparison with the submitted file to `results/predict/repro/summary.json`. The copy of that log in this repository comes from a clean environment built from `requirements.txt` on one GPU (`results/verify_release/`). Speed: about 1.2 s per image on one GPU, about 50 s on a CPU.

Python 3.11 was used. On a minimal Linux image OpenCV needs two system libraries: `apt-get install -y libgl1 libglib2.0-0`.

## Pipeline

1. Proposals. Two YOLO11s-seg detectors (1024 px and 1536 px) propose filament boxes with confidence 0.05 or more.
2. Crop refinement. A box-seeded U-Net segments each box in its own crop (ResNet18 at 256 px and ResNet34 at 384 px averaged for the 1024 px detector, ResNet18 at 256 px for the 1536 px detector, four flips).
3. Paste. Candidates are pasted in detector-score order with pixel claiming (threshold 0.65, minimum area 96 px), so instances never overlap.
4. Selection. A LightGBM model predicts the expected matched IoU of every pasted instance. Instances at or below 0.24 are dropped.
5. Stage 2. Every kept instance is segmented again in a rotation-normalised 384 x 128 crop by a ResNet34 U-Net (five fold models, four flips, threshold 0.40).

A heavier variant, version 11 (documented in `experiments/v11/`), replaces stage 2 by fine-tuned SAM 2.1 models. It scores 0.4725 out of fold and is about eleven times slower.

## Links

| What | Link |
|---|---|
| Competition | https://www.kaggle.com/competitions/filament-segmentation-2026 |
| Competition data (MAGFiLO 1.0, Kaggle 2026 split) | https://www.kaggle.com/competitions/filament-segmentation-2026/data |
| Organisers' self-evaluation notebook | https://www.kaggle.com/code/azimahmadzadeh/self-evaluation-notebook |
| MAGFiLO dataset paper | https://doi.org/10.1038/s41597-024-03876-y |
| Data mirror used by the training jobs | `omkar334/solar-filament-segmentation-2026-data` on the Hugging Face Hub. It is a private copy of the competition archive, read by `modal_app.py`. It is not needed to reproduce the predictions; use the Kaggle data page |
| Index of all experiments | [experiments/README.md](experiments/README.md) |
| Long-form method report | [experiments/REPORT.md](experiments/REPORT.md) |
| Dated log of every experiment and trick tried | [experiments/CHANGELOG.md](experiments/CHANGELOG.md) |
| First-round baselines | [experiments/MODEL_EXPERIMENTS.md](experiments/MODEL_EXPERIMENTS.md) |
| Literature and public solutions reviewed | [experiments/LITERATURE_REVIEW.md](experiments/LITERATURE_REVIEW.md) |
| SAM 2.1 variant (v11) | [experiments/v11/](experiments/v11/) |
| Technical report | [report/report.pdf](report/report.pdf) |
| Notebook | [notebooks/solar_filament_pipeline.ipynb](notebooks/solar_filament_pipeline.ipynb) |

Scripts, by purpose:

| Purpose | Script |
|---|---|
| Predict a folder of images and write the CSV | [scripts/predict.py](scripts/predict.py) |
| Train detectors, crop refiners and the dense U-Net (GPU jobs) | [modal_app.py](modal_app.py) |
| Paste rules and selector training | [scripts/postproc_lab.py](scripts/postproc_lab.py) |
| Stage 2 training and application | [scripts/stage2_refiner.py](scripts/stage2_refiner.py), [scripts/stage2_apply.py](scripts/stage2_apply.py) |
| SAM 2.1 stage 2 (v11) | [scripts/sam2_refiner.py](scripts/sam2_refiner.py) |
| Rubric metrics (PQ, Dice, IoU, relations) | [scripts/rubric_metrics.py](scripts/rubric_metrics.py) |
| Error analysis | [scripts/error_lab.py](scripts/error_lab.py) |
| Collect the final weights | [scripts/collect_weights.py](scripts/collect_weights.py) |
| Build and execute the notebook | [scripts/build_notebook.py](scripts/build_notebook.py) |
| Clean-environment check of this repository | [scripts/verify_release.py](scripts/verify_release.py) |

The full script to log table is in [experiments/README.md](experiments/README.md).

## Data and rules

Only the training split of the competition data was used for training. No external labels, no public MAGFiLO test labels and no hard-coded predictions were used. Pretrained initialisations are public (COCO YOLO11s-seg, ImageNet ResNets). The images in `demo_images/` are three GONG H-alpha test images of the competition data (MAGFiLO, CC BY-NC 4.0, NSO Integrated Synoptic Program).

## Layout

| Path | Content |
|---|---|
| `src/solar_filament/` | Library: data, models, post-processing, pipeline |
| `scripts/` | Prediction, training stages, validation labs, metrics. Every script logs to `results/<script name>/` |
| `tests/` | Checks of the metric code |
| `results/` | Logs and summaries cited in the report |
| `report/` | Technical report (PDF and LaTeX source) |
| `configs/` | Exact training and inference settings of the submitted pipeline |
| `experiments/` | Long-form report, dated experiment log, rejected ideas, and the heavier SAM 2.1 variant (v11) |

## License

Apache License 2.0 for the code and the weights (see `LICENSE` and `NOTICE`). The two detectors are fine-tuned from Ultralytics YOLO11, which is AGPL-3.0; `NOTICE` explains what that means for reuse. The competition data keeps its own terms.
