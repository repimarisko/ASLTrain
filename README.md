# ASL Train

A clean, portable PyTorch pipeline for **American Sign Language (ASL)** gesture recognition — featuring automatic dataset sanitization, 2-stage transfer learning (`EfficientNet-B0` default with configurable backbones), full test-set evaluation, ONNX export, and a real-time OpenCV webcam demo.

## Key Improvements

- **Automatic Dataset Sanitization**: Automatically detects and removes nested duplicate folders in Massey ASL archives (`asl_dataset/asl_dataset/`) so `ImageFolder` trains on the true **36 classes** (`0–9`, `a–z`) instead of a corrupted 37th duplicate class.
- **Portable Acceleration**: Auto-selects `CUDA → Apple Silicon MPS → CPU` with CUDA AMP support.
- **2-Stage Fine-Tuning**: Warms up the regularized classifier head before unfreezing the full backbone with differential learning rates (`AdamW` + `CosineAnnealingLR`, label smoothing, gradient clipping, early stopping).
- **Stratified 70/15/15 Split & ASL Augmentations**: Deterministic `train`/`val`/`test` split (plus optional `--split-mode signer` for unseen-signer evaluation) and ASL-friendly augmentations applied strictly to `train`.
- **Self-Contained Checkpoints & ONNX Export**: Saves weights alongside class labels and preprocessing config, exports verified `.onnx` models, and supports unified `.pth` / `.onnx` inference.

## Project Structure

```text
ASLTrain/
├── app.ipynb            # Clean experiment & training runner notebook
├── pyproject.toml       # uv / PEP 621 project dependencies
├── requirements.txt     # pip / Google Colab compatible requirements
└── src/
    ├── config.py        # TrainConfig, seeding, and CUDA/MPS/CPU auto-detection
    ├── data.py          # Downloader, duplicate-folder sanitizer, splits, augmentations
    ├── model.py         # Backbone factory & self-contained checkpoint I/O
    ├── train.py         # 2-stage training loop + CLI
    ├── evaluate.py      # Top-1/Top-3 acc, F1, confusion matrix, per-signer metrics
    ├── export_onnx.py   # ONNX exporter + PyTorch parity verification
    ├── predict.py       # Single-image / folder inference (.pth & .onnx)
    └── webcam.py        # Real-time OpenCV webcam demo (ROI + smoothing + optional MediaPipe)
```

## Setup

### Using `uv` (Recommended)

```bash
uv sync --python 3.11
```

Optional extras:
```bash
uv sync --python 3.11 --extra wandb      # Optional Weights & Biases tracking
uv sync --python 3.11 --extra mediapipe  # Optional MediaPipe auto hand cropping in webcam
```

### Using `pip` / Google Colab

```bash
pip install -r requirements.txt
```

## Usage

### 1. Run via Notebook (`app.ipynb`)

Open `app.ipynb` with the `.venv` kernel, or execute headlessly:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace app.ipynb
```

### 2. Train via CLI

```bash
# Default EfficientNet-B0 on Massey ASL (36 classes)
.venv/bin/python -m src.train

# Switch backbone or use a custom local ImageFolder dataset
.venv/bin/python -m src.train --backbone mobilenet_v3_large --data-dir path/to/dataset

# Test generalization to unseen signers
.venv/bin/python -m src.train --split-mode signer --output-dir outputs_signer

# Enable optional Weights & Biases logging
.venv/bin/python -m src.train --wandb
```

### 3. Export to ONNX & Run Inference

```bash
# Export & verify numerical parity
.venv/bin/python -m src.export_onnx --checkpoint artifacts/asl_best.pth --output artifacts/asl_best.onnx

# Predict an image or directory (works with both .pth and .onnx)
.venv/bin/python -m src.predict --model artifacts/asl_best.onnx --input path/to/hand.jpg --top-k 5

# Launch live webcam demo (keys: q=quit, m=mirror, r=reset smoothing)
.venv/bin/python -m src.webcam --model artifacts/asl_best.onnx --threshold 0.60
```

## Outputs

- `artifacts/asl_best.pth` (and copy at `asl_model.pth`) — best validation checkpoint with class metadata.
- `artifacts/asl_best.onnx` + `artifacts/asl_best.meta.json` — verified ONNX model & metadata.
- `outputs/history.csv`, `outputs/training_curves.png`, `outputs/confusion_matrix.png`, `outputs/test_metrics.json`, `outputs/classification_report.txt`.
