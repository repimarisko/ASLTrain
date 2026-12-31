"""Export trained PyTorch ASL checkpoint to ONNX and verify numerical parity."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.model import load_checkpoint


def export_to_onnx(
    checkpoint_path: str | Path = "artifacts/asl_best.pth",
    onnx_path: str | Path = "artifacts/asl_best.onnx",
    opset: int = 17,
    verify: bool = True,
) -> dict[str, Any]:
    """Export a self-contained PyTorch checkpoint to ONNX with companion metadata JSON."""
    model, ckpt = load_checkpoint(checkpoint_path, device="cpu")
    model.eval()

    img_size = int(ckpt.get("img_size", 224))
    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Use legacy TorchScript-based exporter (dynamo=False) for reliable single-file ONNX output
    export_kwargs: dict[str, Any] = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        "opset_version": opset,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(model, dummy_input, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, str(out_path), **export_kwargs)

    # Save companion metadata JSON for standalone ONNX inference
    meta_path = out_path.with_suffix(".meta.json")
    meta = {
        "backbone": ckpt["backbone"],
        "num_classes": ckpt["num_classes"],
        "classes": ckpt["classes"],
        "class_to_idx": ckpt["class_to_idx"],
        "img_size": img_size,
        "mean": ckpt["mean"],
        "std": ckpt["std"],
        "best_val_acc": ckpt.get("best_val_acc"),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    result: dict[str, Any] = {
        "onnx_path": str(out_path),
        "meta_path": str(meta_path),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "opset": opset,
    }

    if verify:
        onnx_model = onnx.load(str(out_path))
        onnx.checker.check_model(onnx_model)

        session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_out = model(dummy_input).numpy()

        # Warmup + benchmark ONNX Runtime CPU latency
        _ = session.run(None, {"input": dummy_input.numpy()})
        t0 = time.perf_counter()
        runs = 10
        ort_out = None
        for _ in range(runs):
            ort_out = session.run(None, {"input": dummy_input.numpy()})[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0 / runs

        max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
        result["parity_max_abs_diff"] = max_abs_diff
        result["parity_passed"] = max_abs_diff < 1e-4
        result["ort_cpu_latency_ms"] = round(latency_ms, 2)

        print(
            f"ONNX export verified: {out_path} ({result['size_mb']} MB) | "
            f"max_abs_diff={max_abs_diff:.2e} | ORT CPU latency={latency_ms:.2f} ms/img"
        )
    else:
        print(f"ONNX exported to: {out_path} ({result['size_mb']} MB)")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained ASL checkpoint to ONNX.")
    parser.add_argument("--checkpoint", default="artifacts/asl_best.pth")
    parser.add_argument("--output", default="artifacts/asl_best.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    export_to_onnx(
        checkpoint_path=args.checkpoint,
        onnx_path=args.output,
        opset=args.opset,
        verify=not args.no_verify,
    )


if __name__ == "__main__":
    main()
