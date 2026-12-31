"""Dataset downloading, sanitization (duplicate-folder fix), splitting, and transforms."""

from __future__ import annotations

import re
import shutil
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

from src.config import TrainConfig, resolve_num_workers

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IGNORED_DIRS = {"__MACOSX", ".ipynb_checkpoints"}
SIGNER_PATTERN = re.compile(r"^(hand\d+)_", re.IGNORECASE)


@dataclass
class DataBundle:
    """Structured container for dataloaders and dataset metadata."""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    classes: list[str]
    class_to_idx: dict[str, int]
    dataset_root: Path
    split_summary: dict[str, Any]
    test_samples: list[tuple[str, int]]
    test_signers: list[str]


def _is_image_file(path: Path) -> bool:
    return path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_EXTENSIONS


def _visible_subdirs(directory: Path) -> list[Path]:
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name not in IGNORED_DIRS
    )


def _count_direct_images(directory: Path) -> int:
    return sum(1 for p in directory.iterdir() if _is_image_file(p))


def extract_signer_id(filepath: str | Path) -> str:
    """Extract signer prefix (e.g. 'hand1' from 'hand1_a_bot_seg_1_cropped.jpeg')."""
    name = Path(filepath).name
    match = SIGNER_PATTERN.match(name)
    return match.group(1).lower() if match else "unknown"


def download_and_extract_dataset(url: str, save_dir: str | Path) -> Path:
    """Download a ZIP archive from URL, verify integrity, and extract it."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    zip_path = save_path / "asl_dataset.zip"

    print(f"Downloading dataset from:\n  {url}")
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as response:
        response.raise_for_status()
        total_bytes = int(response.headers.get("content-length", 0))
        with (
            open(zip_path, "wb") as f,
            tqdm(
                total=total_bytes or None,
                unit="B",
                unit_scale=True,
                desc="Downloading",
            ) as pbar,
        ):
            for chunk in response.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

    if not zipfile.is_zipfile(zip_path):
        zip_path.unlink(missing_ok=True)
        raise ValueError(
            "Downloaded file is not a valid ZIP archive (the URL may have expired or returned HTML). "
            "Pass a valid --dataset-url or point --data-dir to a local ImageFolder directory."
        )

    print(f"Extracting archive into '{save_path}'...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(save_path)

    zip_path.unlink(missing_ok=True)
    print("Download and extraction complete.")
    return save_path


def sanitize_dataset_root(data_dir: str | Path, remove_nested_duplicates: bool = True) -> Path:
    """Resolve the true ImageFolder root and remove Massey-style nested duplicate folders.

    Known bug in Massey ASL zips (Kaggle `ayuraj/asl-dataset` & old Dropbox mirror):
    Extracting creates both `asl_dataset/{0..9, a..z}` AND a duplicate nested
    `asl_dataset/asl_dataset/{0..9, a..z}`. Standard `ImageFolder` mistakenly treats
    `asl_dataset/` as a 37th class containing duplicates of all 36 real classes,
    capping achievable accuracy at ~50%.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    # Remove macOS extraction artifacts if present
    macosx_dir = root / "__MACOSX"
    if macosx_dir.exists() and macosx_dir.is_dir():
        shutil.rmtree(macosx_dir)

    # Walk down single-wrapper folders (e.g. asl_dataset/asl_dataset when top-level has no classes)
    while True:
        subdirs = _visible_subdirs(root)
        if len(subdirs) == 1 and _count_direct_images(subdirs[0]) == 0:
            root = subdirs[0]
            continue
        break

    subdirs = _visible_subdirs(root)
    class_dirs = [d for d in subdirs if _count_direct_images(d) > 0]
    non_class_dirs = [d for d in subdirs if _count_direct_images(d) == 0]

    if not class_dirs:
        raise ValueError(
            f"No class subdirectories containing images were found under '{root}'. "
            f"Found subdirectories: {[d.name for d in subdirs]}"
        )

    class_names = {d.name for d in class_dirs}
    for candidate in non_class_dirs:
        nested_subdirs = {d.name for d in _visible_subdirs(candidate)}
        overlap = len(nested_subdirs & class_names)
        if nested_subdirs and overlap >= max(2, int(0.5 * len(class_names))):
            if remove_nested_duplicates:
                print(
                    f"[Sanitizer] Detected nested duplicate directory '{candidate}' "
                    f"matching {overlap}/{len(class_names)} sibling classes. Removing duplicate folder..."
                )
                shutil.rmtree(candidate)
            else:
                print(
                    f"[Sanitizer] Ignoring nested duplicate directory '{candidate}' "
                    f"matching {overlap}/{len(class_names)} sibling classes."
                )

    return root


def scan_imagefolder(dataset_root: Path) -> tuple[list[tuple[str, int]], list[str], dict[str, int], list[str]]:
    """Scan a sanitized ImageFolder root cleanly, ignoring non-class directories."""
    subdirs = [d for d in _visible_subdirs(dataset_root) if _count_direct_images(d) > 0]
    if not subdirs:
        raise ValueError(f"No valid class folders found in '{dataset_root}'.")

    classes = sorted(d.name for d in subdirs)
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

    samples: list[tuple[str, int]] = []
    signers: list[str] = []
    for cls_name in classes:
        cls_dir = dataset_root / cls_name
        label = class_to_idx[cls_name]
        for img_path in sorted(cls_dir.iterdir()):
            if _is_image_file(img_path):
                samples.append((str(img_path), label))
                signers.append(extract_signer_id(img_path))

    return samples, classes, class_to_idx, signers


class ASLSubsetDataset(Dataset):
    """Dataset holding explicit (filepath, label) pairs with its own transform."""

    def __init__(
        self,
        samples: list[tuple[str, int]],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def build_transforms(
    img_size: int = 224,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> tuple[transforms.Compose, transforms.Compose]:
    """Build ASL-friendly training augmentations and clean evaluation transforms."""
    train_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=15,
                translate=(0.08, 0.08),
                scale=(0.88, 1.12),
                shear=6,
            ),
            transforms.RandomPerspective(distortion_scale=0.15, p=0.3),
            transforms.ColorJitter(
                brightness=0.25,
                contrast=0.25,
                saturation=0.20,
                hue=0.04,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.10), ratio=(0.3, 3.3)),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, eval_transform


def _split_indices(
    labels: list[int],
    signers: list[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    split_mode: str,
    seed: int,
) -> tuple[list[int], list[int], list[int]]:
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

    indices = np.arange(len(labels))
    y = np.array(labels)

    if split_mode == "signer":
        unique_signers = sorted(set(signers))
        if len(unique_signers) < 3 or unique_signers == ["unknown"]:
            print(
                f"[Warning] Signer split requested, but only signers {unique_signers} were found. "
                "Falling back to stratified split."
            )
            split_mode = "stratified"
        else:
            groups = np.array(signers)
            gss1 = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
            train_val_idx, test_idx = next(gss1.split(indices, y, groups))
            relative_val = val_ratio / (train_ratio + val_ratio)
            gss2 = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=seed)
            tr_sub, va_sub = next(gss2.split(train_val_idx, y[train_val_idx], groups[train_val_idx]))
            train_idx = train_val_idx[tr_sub]
            val_idx = train_val_idx[va_sub]
            return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()

    # Default: deterministic stratified split
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_ratio,
        stratify=y,
        random_state=seed,
    )
    relative_val = val_ratio / (train_ratio + val_ratio)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val,
        stratify=y[train_val_idx],
        random_state=seed,
    )
    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()


def prepare_dataloaders(config: TrainConfig, device) -> DataBundle:
    """Ensure dataset is present and clean, perform stratified split, and build DataLoaders."""
    data_path = Path(config.data_dir)
    if not data_path.exists() or not any(data_path.iterdir()):
        download_and_extract_dataset(config.dataset_url, data_path)

    dataset_root = sanitize_dataset_root(data_path, remove_nested_duplicates=True)
    samples, classes, class_to_idx, signers = scan_imagefolder(dataset_root)

    labels = [label for _, label in samples]
    train_idx, val_idx, test_idx = _split_indices(
        labels=labels,
        signers=signers,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        split_mode=config.split_mode,
        seed=config.seed,
    )

    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    test_samples = [samples[i] for i in test_idx]
    test_signers = [signers[i] for i in test_idx]

    train_transform, eval_transform = build_transforms(
        img_size=config.img_size,
        mean=config.mean,
        std=config.std,
    )

    train_ds = ASLSubsetDataset(train_samples, transform=train_transform)
    val_ds = ASLSubsetDataset(val_samples, transform=eval_transform)
    test_ds = ASLSubsetDataset(test_samples, transform=eval_transform)

    num_workers = resolve_num_workers(config.num_workers, device)
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    class_counts = Counter(labels)
    signer_counts = Counter(signers)
    split_summary = {
        "dataset_root": str(dataset_root),
        "num_classes": len(classes),
        "classes": classes,
        "total_images": len(samples),
        "train_images": len(train_samples),
        "val_images": len(val_samples),
        "test_images": len(test_samples),
        "min_per_class": min(class_counts.values()),
        "max_per_class": max(class_counts.values()),
        "split_mode": config.split_mode,
        "detected_signers": dict(sorted(signer_counts.items())),
    }

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        classes=classes,
        class_to_idx=class_to_idx,
        dataset_root=dataset_root,
        split_summary=split_summary,
        test_samples=test_samples,
        test_signers=test_signers,
    )
