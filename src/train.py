"""2-stage ASL transfer learning pipeline with local-first tracking & optional W&B."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm.auto import tqdm

from src.config import TrainConfig, describe_hardware, get_device, seed_everything
from src.data import prepare_dataloaders
from src.evaluate import (
    evaluate_model,
    save_evaluation_artifacts,
    save_training_curves,
)
from src.model import (
    SUPPORTED_BACKBONES,
    build_model,
    count_parameters,
    freeze_backbone,
    get_differential_param_groups,
    load_checkpoint,
    save_checkpoint,
    unfreeze_all,
)


def _train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    scaler: torch.amp.GradScaler | None = None,
    desc: str = "Train",
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    use_cuda_amp = device.type == "cuda" and scaler is not None

    pbar = tqdm(loader, desc=desc, leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")

        optimizer.zero_grad(set_to_none=True)

        if use_cuda_amp:
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += batch_size
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100.0 * correct / max(1, total):.1f}%")

    return running_loss / max(1, total), 100.0 * correct / max(1, total)


def train_pipeline(config: TrainConfig) -> dict[str, Any]:
    """Execute end-to-end data prep, 2-stage training, best-checkpoint saving, and test evaluation."""
    seed_everything(config.seed)
    device = get_device(config.device)
    hw_info = describe_hardware(device)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("ASL Training Pipeline")
    for k, v in hw_info.items():
        print(f"  {k:<14}: {v}")
    print(f"  {'backbone':<14}: {config.backbone}")
    print(f"  {'epochs':<14}: {config.warmup_epochs} warmup + {config.finetune_epochs} fine-tune = {config.total_epochs}")
    print("=" * 68)

    # 1. Data preparation & sanitization
    data_bundle = prepare_dataloaders(config, device)
    s = data_bundle.split_summary
    print(
        f"Dataset ready: {s['dataset_root']} | {s['num_classes']} classes | "
        f"{s['total_images']} images (train={s['train_images']}, val={s['val_images']}, test={s['test_images']}) | "
        f"per-class min/max={s['min_per_class']}/{s['max_per_class']}"
    )
    if s["detected_signers"] and list(s["detected_signers"].keys()) != ["unknown"]:
        print(f"Detected signers: {s['detected_signers']}")

    # 2. Optional W&B
    wandb_run = None
    if config.use_wandb:
        try:
            import wandb

            wandb_run = wandb.init(
                project=config.wandb_project,
                name=config.run_name,
                config=config.to_dict(),
            )
        except ImportError:
            print("[Warning] --wandb requested, but `wandb` is not installed. Continuing with local logging only.")

    # 3. Model & loss
    model = build_model(
        backbone=config.backbone,
        num_classes=len(data_bundle.classes),
        dropout=config.dropout,
        pretrained=config.pretrained,
    ).to(device)
    total_params, _ = count_parameters(model)
    print(f"Model: {config.backbone} ({total_params / 1e6:.2f}M parameters)")

    train_criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history: list[dict[str, Any]] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    start_all = time.time()

    # Helper to run an epoch stage
    def _run_stage_epoch(
        epoch_num: int,
        stage_name: str,
        optimizer: optim.Optimizer,
        scheduler: optim.lr_scheduler.LRScheduler | None,
    ) -> bool:
        nonlocal best_val_acc, best_val_loss, best_epoch, epochs_without_improvement

        t0 = time.time()
        train_loss, train_acc = _train_one_epoch(
            model=model,
            loader=data_bundle.train_loader,
            criterion=train_criterion,
            optimizer=optimizer,
            device=device,
            grad_clip=config.grad_clip,
            scaler=scaler,
            desc=f"Epoch {epoch_num:02d}/{config.total_epochs} [{stage_name}]",
        )
        val_res = evaluate_model(
            model=model,
            loader=data_bundle.val_loader,
            criterion=eval_criterion,
            device=device,
            classes=data_bundle.classes,
        )
        if scheduler is not None:
            scheduler.step()

        elapsed = time.time() - t0
        lrs = [pg["lr"] for pg in optimizer.param_groups]
        current_lr = lrs[-1]

        improved = (val_res.top1_acc > best_val_acc) or (
            abs(val_res.top1_acc - best_val_acc) < 1e-6 and val_res.loss < best_val_loss
        )
        marker = ""
        if improved:
            best_val_acc = val_res.top1_acc
            best_val_loss = val_res.loss
            best_epoch = epoch_num
            epochs_without_improvement = 0
            save_checkpoint(
                config.checkpoint_path,
                model,
                backbone=config.backbone,
                classes=data_bundle.classes,
                class_to_idx=data_bundle.class_to_idx,
                img_size=config.img_size,
                mean=config.mean,
                std=config.std,
                dropout=config.dropout,
                epoch=epoch_num,
                best_val_acc=best_val_acc,
                best_val_loss=best_val_loss,
                config_dict=config.to_dict(),
                legacy_copy_path=config.legacy_checkpoint_path,
            )
            marker = "  ★ best"
        elif stage_name == "finetune":
            epochs_without_improvement += 1

        row = {
            "epoch": epoch_num,
            "stage": stage_name,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 2),
            "val_loss": round(val_res.loss, 4),
            "val_acc": round(val_res.top1_acc, 2),
            "val_top3_acc": round(val_res.top3_acc, 2),
            "val_macro_f1": round(val_res.macro_f1, 2),
            "lr": float(current_lr),
            "epoch_time_sec": round(elapsed, 2),
        }
        history.append(row)

        print(
            f"Epoch [{epoch_num:02d}/{config.total_epochs}] ({stage_name:<8}) | "
            f"train_loss={train_loss:.4f} acc={train_acc:5.2f}% | "
            f"val_loss={val_res.loss:.4f} acc={val_res.top1_acc:5.2f}% top3={val_res.top3_acc:5.2f}% f1={val_res.macro_f1:5.2f}% | "
            f"{elapsed:4.1f}s{marker}"
        )

        if wandb_run is not None:
            wandb_run.log(row)

        if stage_name == "finetune" and epochs_without_improvement >= config.early_stopping_patience:
            print(
                f"Early stopping triggered after {config.early_stopping_patience} epochs "
                f"without validation improvement (best epoch: {best_epoch})."
            )
            return True
        return False

    # Stage 1: Warmup classifier head
    epoch_cursor = 0
    if config.warmup_epochs > 0:
        freeze_backbone(model, config.backbone)
        _, trainable = count_parameters(model)
        print(f"\n--- Stage 1: Head Warmup ({config.warmup_epochs} epochs, {trainable:,} trainable params) ---")
        warmup_optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.warmup_lr,
            weight_decay=config.weight_decay,
        )
        for _ in range(config.warmup_epochs):
            epoch_cursor += 1
            _run_stage_epoch(epoch_cursor, "warmup", warmup_optimizer, scheduler=None)

    # Stage 2: Unfreeze all with differential learning rates + CosineAnnealingLR
    if config.finetune_epochs > 0:
        unfreeze_all(model)
        _, trainable = count_parameters(model)
        print(f"\n--- Stage 2: Full Fine-Tuning ({config.finetune_epochs} epochs, {trainable:,} trainable params) ---")
        param_groups = get_differential_param_groups(
            model,
            config.backbone,
            backbone_lr=config.backbone_lr,
            head_lr=config.head_lr,
        )
        ft_optimizer = optim.AdamW(param_groups, weight_decay=config.weight_decay)
        ft_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            ft_optimizer,
            T_max=config.finetune_epochs,
            eta_min=1e-6,
        )
        for _ in range(config.finetune_epochs):
            epoch_cursor += 1
            should_stop = _run_stage_epoch(epoch_cursor, "finetune", ft_optimizer, ft_scheduler)
            if should_stop:
                break

    total_time = time.time() - start_all
    print(
        f"\nTraining finished in {total_time:.1f}s | Best Val Top-1: {best_val_acc:.2f}% "
        f"(Val Loss: {best_val_loss:.4f} at epoch {best_epoch})"
    )

    # 4. Save training history & curves
    history_df = pd.DataFrame(history)
    history_csv = out_dir / "history.csv"
    history_json = out_dir / "history.json"
    curves_png = out_dir / "training_curves.png"
    history_df.to_csv(history_csv, index=False)
    history_json.write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_training_curves(history_df, curves_png, warmup_epochs=config.warmup_epochs)

    # 5. Evaluate best checkpoint on held-out test set
    best_model, _ = load_checkpoint(config.checkpoint_path, device=device)
    test_res = evaluate_model(
        model=best_model,
        loader=data_bundle.test_loader,
        criterion=eval_criterion,
        device=device,
        classes=data_bundle.classes,
        signers=data_bundle.test_signers,
    )
    eval_files = save_evaluation_artifacts(test_res, data_bundle.classes, out_dir)

    print("\n" + "=" * 68)
    print("Held-Out Test Set Evaluation (Best Checkpoint)")
    print(f"  Test Loss        : {test_res.loss:.4f}")
    print(f"  Test Top-1 Acc   : {test_res.top1_acc:.2f}%")
    print(f"  Test Top-3 Acc   : {test_res.top3_acc:.2f}%")
    print(f"  Test Macro F1    : {test_res.macro_f1:.2f}%")
    print(f"  Test Weighted F1 : {test_res.weighted_f1:.2f}%")
    if test_res.per_signer:
        print("  Per-Signer Acc   :")
        for signer_name, stats in test_res.per_signer.items():
            print(f"    - {signer_name}: {stats['accuracy']:.2f}% ({stats['correct']}/{stats['total']})")
    if test_res.top_confusions:
        top3_conf = ", ".join(
            f"{c['true_class']}→{c['pred_class']}({c['count']})" for c in test_res.top_confusions[:5]
        )
        print(f"  Top Confusions   : {top3_conf}")
    else:
        print("  Top Confusions   : None (100% accuracy!)")
    print("=" * 68)

    if wandb_run is not None:
        wandb_run.log(
            {
                "test_loss": test_res.loss,
                "test_top1_acc": test_res.top1_acc,
                "test_top3_acc": test_res.top3_acc,
                "test_macro_f1": test_res.macro_f1,
            }
        )
        wandb_run.finish()

    return {
        "hardware": hw_info,
        "dataset": s,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 2),
        "best_val_loss": round(best_val_loss, 4),
        "training_time_sec": round(total_time, 1),
        "test_loss": round(test_res.loss, 4),
        "test_top1_acc": round(test_res.top1_acc, 2),
        "test_top3_acc": round(test_res.top3_acc, 2),
        "test_macro_f1": round(test_res.macro_f1, 2),
        "test_weighted_f1": round(test_res.weighted_f1, 2),
        "per_signer": test_res.per_signer,
        "top_confusions": test_res.top_confusions,
        "checkpoint_path": str(config.checkpoint_path),
        "legacy_checkpoint_path": str(config.legacy_checkpoint_path),
        "artifacts": {
            "history_csv": str(history_csv),
            "history_json": str(history_json),
            "training_curves": str(curves_png),
            **eval_files,
        },
        "test_samples": data_bundle.test_samples,
        "classes": data_bundle.classes,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an ASL image classifier with 2-stage fine-tuning.")
    parser.add_argument("--data-dir", default="asl_dataset", help="Local dataset directory.")
    parser.add_argument("--dataset-url", default=TrainConfig.dataset_url, help="ZIP download URL if data-dir missing.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for metrics and plots.")
    parser.add_argument("--checkpoint", default="artifacts/asl_best.pth", help="Best checkpoint output path.")
    parser.add_argument("--backbone", default="efficientnet_b0", choices=SUPPORTED_BACKBONES)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=17)
    parser.add_argument("--warmup-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1.5e-4)
    parser.add_argument("--head-lr", type=float, default=6e-4)
    parser.add_argument("--split-mode", default="stratified", choices=("stratified", "signer"))
    parser.add_argument("--device", default=None, choices=("cuda", "mps", "cpu"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb", action="store_true", help="Enable optional Weights & Biases logging.")
    parser.add_argument("--wandb-project", default="asl-classification")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = TrainConfig(
        data_dir=args.data_dir,
        dataset_url=args.dataset_url,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        backbone=args.backbone,
        img_size=args.img_size,
        batch_size=args.batch_size,
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        warmup_lr=args.warmup_lr,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        split_mode=args.split_mode,
        device=args.device,
        seed=args.seed,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
    )
    train_pipeline(cfg)


if __name__ == "__main__":
    main()
