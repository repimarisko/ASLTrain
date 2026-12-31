"""Evaluation metrics, confusion matrix analysis, per-signer breakdown, and plots."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class EvaluationResult:
    """Comprehensive evaluation outputs on validation or test split."""

    loss: float
    top1_acc: float
    top3_acc: float
    macro_f1: float
    weighted_f1: float
    y_true: np.ndarray
    y_pred: np.ndarray
    confusion_matrix: np.ndarray
    report_dict: dict[str, Any]
    report_text: str
    top_confusions: list[dict[str, Any]]
    per_signer: dict[str, dict[str, Any]]


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    classes: list[str],
    signers: list[str] | None = None,
) -> EvaluationResult:
    """Run full evaluation: loss, top-1/top-3 accuracy, macro/weighted F1, confusion matrix."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    top3_correct = 0

    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    k = min(3, len(classes))

    for images, labels in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")

        outputs = model(images)
        loss = criterion(outputs, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        preds = outputs.argmax(dim=1)
        topk_preds = outputs.topk(k, dim=1).indices
        top3_correct += topk_preds.eq(labels.unsqueeze(1)).any(dim=1).sum().item()

        all_targets.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)

    avg_loss = total_loss / max(1, total_samples)
    top1_acc = 100.0 * float((y_pred == y_true).mean())
    top3_acc = 100.0 * (top3_correct / max(1, total_samples))
    macro_f1 = 100.0 * float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = 100.0 * float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    label_ids = list(range(len(classes)))
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=classes,
        digits=4,
        zero_division=0,
    )

    # Extract top off-diagonal confusions
    confusions: list[dict[str, Any]] = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                confusions.append(
                    {
                        "true_class": classes[i],
                        "pred_class": classes[j],
                        "count": int(cm[i, j]),
                    }
                )
    confusions.sort(key=lambda item: item["count"], reverse=True)

    # Optional per-signer breakdown
    per_signer: dict[str, dict[str, Any]] = {}
    if signers is not None and len(signers) == len(y_true):
        unique = set(signers)
        if unique != {"unknown"}:
            buckets: dict[str, list[bool]] = defaultdict(list)
            for s, yt, yp in zip(signers, y_true, y_pred):
                buckets[s].append(bool(yt == yp))
            for signer_name in sorted(buckets):
                hits = buckets[signer_name]
                correct = sum(hits)
                total = len(hits)
                per_signer[signer_name] = {
                    "accuracy": round(100.0 * correct / max(1, total), 2),
                    "correct": int(correct),
                    "total": int(total),
                }

    return EvaluationResult(
        loss=avg_loss,
        top1_acc=top1_acc,
        top3_acc=top3_acc,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        y_true=y_true,
        y_pred=y_pred,
        confusion_matrix=cm,
        report_dict=report_dict,
        report_text=report_text,
        top_confusions=confusions[:15],
        per_signer=per_signer,
    )


def save_training_curves(
    history_df: pd.DataFrame,
    out_path: str | Path,
    warmup_epochs: int = 0,
) -> Path:
    """Plot and save training/validation loss and accuracy curves."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    epochs = history_df["epoch"]
    axes[0].plot(epochs, history_df["train_loss"], marker="o", markersize=4, label="Train Loss")
    axes[0].plot(epochs, history_df["val_loss"], marker="s", markersize=4, label="Val Loss")
    if warmup_epochs > 0 and warmup_epochs < int(epochs.max()):
        axes[0].axvline(warmup_epochs + 0.5, color="gray", linestyle="--", alpha=0.7, label="Unfreeze Backbone")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history_df["train_acc"], marker="o", markersize=4, label="Train Top-1 (%)")
    axes[1].plot(epochs, history_df["val_acc"], marker="s", markersize=4, label="Val Top-1 (%)")
    if "val_top3_acc" in history_df.columns:
        axes[1].plot(epochs, history_df["val_top3_acc"], linestyle=":", marker="^", markersize=3, label="Val Top-3 (%)")
    if warmup_epochs > 0 and warmup_epochs < int(epochs.max()):
        axes[1].axvline(warmup_epochs + 0.5, color="gray", linestyle="--", alpha=0.7, label="Unfreeze Backbone")
    axes[1].set_title("Accuracy Progression")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 102)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def save_confusion_matrix(cm: np.ndarray, classes: list[str], out_path: str | Path) -> Path:
    """Save a crisp heatmap of the confusion matrix."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    n = len(classes)
    size = max(8.0, min(18.0, n * 0.42))
    fig, ax = plt.subplots(figsize=(size, size * 0.88), dpi=150)

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title("Test Set Confusion Matrix", fontsize=13)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(n):
        for j in range(n):
            val = int(cm[i, j])
            if val > 0:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if val > thresh else "black",
                )

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def save_evaluation_artifacts(
    eval_result: EvaluationResult,
    classes: list[str],
    output_dir: str | Path,
) -> dict[str, str]:
    """Persist test metrics, classification report, per-signer stats, and confusion matrix."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / "test_metrics.json"
    report_txt_path = out_dir / "classification_report.txt"
    cm_path = out_dir / "confusion_matrix.png"

    summary = {
        "test_loss": round(eval_result.loss, 4),
        "test_top1_acc": round(eval_result.top1_acc, 2),
        "test_top3_acc": round(eval_result.top3_acc, 2),
        "test_macro_f1": round(eval_result.macro_f1, 2),
        "test_weighted_f1": round(eval_result.weighted_f1, 2),
        "num_samples": int(len(eval_result.y_true)),
        "top_confusions": eval_result.top_confusions,
        "per_signer": eval_result.per_signer,
    }

    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_txt_path.write_text(eval_result.report_text, encoding="utf-8")
    save_confusion_matrix(eval_result.confusion_matrix, classes, cm_path)

    return {
        "test_metrics": str(metrics_path),
        "classification_report": str(report_txt_path),
        "confusion_matrix": str(cm_path),
    }
