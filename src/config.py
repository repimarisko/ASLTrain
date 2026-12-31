"""Configuration, reproducibility, and portable device utilities."""

from __future__ import annotations

import os
import platform
import random
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class TrainConfig:
    """Hyperparameters and paths for ASL training."""

    # Paths & dataset
    data_dir: str = "asl_dataset"
    dataset_url: str = "https://www.kaggle.com/api/v1/datasets/download/ayuraj/asl-dataset"
    output_dir: str = "outputs"
    checkpoint_path: str = "artifacts/asl_best.pth"
    legacy_checkpoint_path: str = "asl_model.pth"

    # Model
    backbone: str = "efficientnet_b0"
    img_size: int = 224
    dropout: float = 0.3
    pretrained: bool = True

    # Data split
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    split_mode: str = "stratified"  # "stratified" or "signer"

    # Training schedule (2-stage fine-tuning)
    batch_size: int = 32
    warmup_epochs: int = 3
    finetune_epochs: int = 17
    warmup_lr: float = 1e-3
    backbone_lr: float = 1.5e-4
    head_lr: float = 6e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    grad_clip: float = 1.0
    early_stopping_patience: int = 6

    # Runtime & logging
    seed: int = 42
    device: str | None = None  # None = auto (cuda -> mps -> cpu)
    num_workers: int | None = None  # None = safe auto-select
    use_wandb: bool = False
    wandb_project: str = "asl-classification"
    run_name: str | None = None

    # Normalization (ImageNet stats)
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    @property
    def total_epochs(self) -> int:
        return self.warmup_epochs + self.finetune_epochs

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_device(preferred: str | None = None) -> torch.device:
    """Select best available accelerator: CUDA -> Apple MPS -> CPU."""
    if preferred:
        pref = preferred.lower()
        if pref == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if pref == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        if pref == "cpu":
            return torch.device("cpu")
        print(f"[Warning] Requested device '{preferred}' unavailable; auto-selecting.")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_num_workers(requested: int | None, device: torch.device) -> int:
    """Choose a safe DataLoader worker count (0 on macOS/MPS to avoid spawn overhead)."""
    if requested is not None:
        return max(0, int(requested))
    if platform.system() == "Darwin" or device.type == "mps":
        return 0
    if device.type == "cuda":
        return min(4, os.cpu_count() or 2)
    return 0


def seed_everything(seed: int = 42) -> None:
    """Make Python, NumPy, and PyTorch deterministic where supported."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def describe_hardware(device: torch.device) -> dict[str, str]:
    """Return a concise hardware summary for logging."""
    info = {
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
    }
    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["cuda_version"] = str(torch.version.cuda)
    elif device.type == "mps":
        info["accelerator"] = "Apple Silicon MPS"
    return info
