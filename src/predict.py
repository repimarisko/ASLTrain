"""Single-image and folder inference supporting both PyTorch (.pth) and ONNX (.onnx)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.config import get_device
from src.data import IMAGE_EXTENSIONS
from src.model import load_checkpoint


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class ASLPredictor:
    """Unified ASL classifier supporting `.pth` (PyTorch) and `.onnx` (ONNX Runtime)."""

    def __init__(self, model_path: str | Path, device: str | None = None) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self.backend = "onnx" if self.model_path.suffix.lower() == ".onnx" else "pytorch"
        self.device = get_device(device)

        if self.backend == "onnx":
            import onnxruntime as ort

            meta_path = self.model_path.with_suffix(".meta.json")
            if not meta_path.exists():
                raise FileNotFoundError(
                    f"Companion metadata file not found: {meta_path}. "
                    "Export ONNX with `python -m src.export_onnx`."
                )
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.classes: list[str] = meta["classes"]
            self.img_size = int(meta["img_size"])
            self.mean = tuple(meta["mean"])
            self.std = tuple(meta["std"])
            self.backbone = meta.get("backbone", "unknown")
            self.session = ort.InferenceSession(
                str(self.model_path),
                providers=["CPUExecutionProvider"],
            )
            self.model = None
        else:
            self.model, ckpt = load_checkpoint(self.model_path, device=self.device)
            self.classes = ckpt["classes"]
            self.img_size = int(ckpt["img_size"])
            self.mean = tuple(ckpt["mean"])
            self.std = tuple(ckpt["std"])
            self.backbone = ckpt.get("backbone", "unknown")
            self.session = None

        self.transform = transforms.Compose(
            [
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean, std=self.std),
            ]
        )

    def predict_probs(self, image: Image.Image | str | Path) -> np.ndarray:
        """Return 1D probability vector over `self.classes` for a single image."""
        if isinstance(image, (str, Path)):
            with Image.open(image) as pil_img:
                pil_img = pil_img.convert("RGB")
                tensor = self.transform(pil_img).unsqueeze(0)
        else:
            tensor = self.transform(image.convert("RGB")).unsqueeze(0)

        if self.backend == "onnx":
            logits = self.session.run(None, {"input": tensor.numpy()})[0][0]
            return _softmax(logits)

        with torch.no_grad():
            logits = self.model(tensor.to(self.device)).cpu().numpy()[0]
        return _softmax(logits)

    def predict(self, image: Image.Image | str | Path, top_k: int = 5) -> list[dict[str, Any]]:
        """Return top-k predictions with labels and confidence scores."""
        probs = self.predict_probs(image)
        k = min(top_k, len(self.classes))
        top_idx = np.argsort(probs)[::-1][:k]
        return [
            {
                "label": self.classes[int(i)],
                "confidence": float(probs[int(i)]),
            }
            for i in top_idx
        ]

    def predict_folder(self, folder: str | Path, top_k: int = 3) -> list[dict[str, Any]]:
        """Run predictions across all image files inside a folder."""
        root = Path(folder)
        image_paths = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        results: list[dict[str, Any]] = []
        for path in image_paths:
            preds = self.predict(path, top_k=top_k)
            results.append({"file": str(path), "predictions": preds})
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ASL image prediction using .pth or .onnx model.")
    parser.add_argument("--model", default="artifacts/asl_best.pth", help="Path to .pth or .onnx model.")
    parser.add_argument("--input", required=True, help="Path to an image file or directory of images.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default=None, choices=("cuda", "mps", "cpu"))
    args = parser.parse_args()

    predictor = ASLPredictor(args.model, device=args.device)
    target = Path(args.input)

    if target.is_dir():
        results = predictor.predict_folder(target, top_k=args.top_k)
        for item in results:
            top1 = item["predictions"][0]
            print(f"{item['file']} -> {top1['label']} ({top1['confidence']*100:.2f}%)")
    else:
        preds = predictor.predict(target, top_k=args.top_k)
        print(f"Predictions for {target} ({predictor.backend}, {predictor.backbone}):")
        for rank, pred in enumerate(preds, start=1):
            print(f"  {rank}. {pred['label']:<6} {pred['confidence']*100:6.2f}%")


if __name__ == "__main__":
    main()
