# Fire and Smoke Detection — V2 Hazard Classifier

This project uses a trained YOLO fire/smoke detector and a second-stage hazard classifier to distinguish real hazards from common visual false positives.

## Project structure

```text
config/       Dataset configuration
dataset/      Local training data (not committed)
models/       YOLO weights
outputs/      Generated V2 features and hazard model (not committed)
scripts/      Training entry point and pipeline scripts
src/          Detection and inference code
```

## Requirements

- Ubuntu/Linux
- Python 3.10 or newer
- `pip`
- NVIDIA GPU and CUDA-enabled PyTorch are recommended; CPU works but is slower.

## Ubuntu setup

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

Install the CUDA-enabled PyTorch build appropriate for the machine if GPU acceleration is required.

## Data and YOLO model placement

Place the merged YOLO dataset under `dataset/merged/`. It must contain the train, validation, and test image splits referenced by `config/dataset.yaml`.

Place these negative-image ZIP archives directly under `dataset/negatives/` (they are read in place and must not be manually extracted):

- `cigarette.zip`
- `dust.zip`
- `gas stove.zip`
- `steam.zip`
- `welding_1.zip` and/or `welding_2.zip`

Place the trained YOLO checkpoint at `models/best.pt`.

## Train V2

Run this single command from the project root:

```bash
python3 scripts/run_v2_training.py
```

For a larger batch size on a GPU with sufficient memory:

```bash
python3 scripts/run_v2_training.py --batch-size 32
```

The runner checks Python, dependencies, CUDA/GPU, dataset inputs, negative ZIP categories, and `models/best.pt`. It then extracts batched YOLO features, reads negatives directly from ZIP files, keeps train/validation/test split separation, creates image-level features for zero-detection negatives, balances only training data, and trains on the train split while reporting validation/test metrics.

The trained hazard classifier and metadata are saved to `outputs/hazard_model/`.

To validate setup without processing data:

```bash
python3 scripts/run_v2_training.py --dry-run
```

## Inference

After training, use the existing inference script:

```bash
python3 tests/test_inference.py --image path/to/image.jpg
```

It uses `models/best.pt` and automatically loads `outputs/hazard_model/hazard_classifier.pkl` when present. Results are written under `outputs/test_inference/`.

`dataset/` and `outputs/` are intentionally not committed to GitHub. The repository also ignores ZIP archives and model checkpoints by default, except for `models/best.pt`.
