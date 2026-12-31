"""Model factory, 2-stage fine-tuning helpers, and self-contained checkpoint I/O."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models

SUPPORTED_BACKBONES = (
    "efficientnet_b0",
    "resnet18",
    "mobilenet_v3_large",
    "convnext_tiny",
)


def build_model(
    backbone: str,
    num_classes: int,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    """Create a pretrained CNN backbone with a regularized classification head."""
    name = backbone.lower()
    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        return model

    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[2] = nn.Dropout(p=dropout, inplace=True)
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model

    if name == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(
        f"Unsupported backbone '{backbone}'. Supported options: {', '.join(SUPPORTED_BACKBONES)}"
    )


def _head_module(model: nn.Module, backbone: str) -> nn.Module:
    name = backbone.lower()
    if name == "resnet18":
        return model.fc
    return model.classifier


def freeze_backbone(model: nn.Module, backbone: str) -> None:
    """Freeze all backbone weights, leaving only the classifier head trainable."""
    for param in model.parameters():
        param.requires_grad = False
    for param in _head_module(model, backbone).parameters():
        param.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    """Enable gradients on all layers for full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True


def get_differential_param_groups(
    model: nn.Module,
    backbone: str,
    backbone_lr: float,
    head_lr: float,
) -> list[dict[str, Any]]:
    """Split parameters into backbone and classifier head with distinct learning rates."""
    head = _head_module(model, backbone)
    head_param_ids = {id(p) for p in head.parameters()}

    backbone_params = [p for p in model.parameters() if id(p) not in head_param_ids and p.requires_grad]
    head_params = [p for p in head.parameters() if p.requires_grad]

    return [
        {"params": backbone_params, "lr": backbone_lr},
        {"params": head_params, "lr": head_lr},
    ]


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    backbone: str,
    classes: list[str],
    class_to_idx: dict[str, int],
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    dropout: float,
    epoch: int,
    best_val_acc: float,
    best_val_loss: float,
    config_dict: dict[str, Any] | None = None,
    legacy_copy_path: str | Path | None = None,
) -> Path:
    """Save a self-contained PyTorch checkpoint with all inference metadata."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model_state_dict": model.state_dict(),
        "backbone": backbone,
        "num_classes": len(classes),
        "classes": classes,
        "class_to_idx": class_to_idx,
        "img_size": img_size,
        "mean": list(mean),
        "std": list(std),
        "dropout": dropout,
        "epoch": epoch,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "config": config_dict or {},
    }
    torch.save(payload, ckpt_path)

    if legacy_copy_path:
        legacy = Path(legacy_copy_path)
        if legacy.resolve() != ckpt_path.resolve():
            legacy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ckpt_path, legacy)

    return ckpt_path


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a self-contained ASL checkpoint and reconstruct the model in eval mode."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise ValueError(
            f"'{ckpt_path}' does not contain 'model_state_dict' metadata. "
            "Please retrain using the updated pipeline."
        )

    model = build_model(
        backbone=checkpoint["backbone"],
        num_classes=checkpoint["num_classes"],
        dropout=checkpoint.get("dropout", 0.3),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint
