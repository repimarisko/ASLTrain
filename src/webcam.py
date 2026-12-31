"""Real-time ASL webcam demo with ROI box, temporal smoothing, and optional MediaPipe hand crop."""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.predict import ASLPredictor


def _init_mediapipe_hands():
    try:
        import mediapipe as mp

        hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        return hands
    except Exception:
        return None


def _detect_hand_bbox(frame_rgb: np.ndarray, hands_detector, pad_ratio: float = 0.25) -> tuple[int, int, int, int] | None:
    """Return square padded (x1, y1, x2, y2) bounding box around detected hand, or None."""
    h, w, _ = frame_rgb.shape
    results = hands_detector.process(frame_rgb)
    if not results.multi_hand_landmarks:
        return None

    lm = results.multi_hand_landmarks[0].landmark
    xs = [p.x * w for p in lm]
    ys = [p.y * h for p in lm]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    side = max(x_max - x_min, y_max - y_min) * (1.0 + pad_ratio * 2)
    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0

    x1 = max(0, int(cx - side / 2.0))
    y1 = max(0, int(cy - side / 2.0))
    x2 = min(w, int(cx + side / 2.0))
    y2 = min(h, int(cy + side / 2.0))
    if x2 - x1 < 32 or y2 - y1 < 32:
        return None
    return x1, y1, x2, y2


def run_webcam(
    model_path: str | Path = "artifacts/asl_best.pth",
    camera_id: int = 0,
    roi_size: int = 320,
    smooth_window: int = 8,
    threshold: float = 0.60,
    auto_hand: bool = False,
    mirror: bool = True,
    device: str | None = None,
) -> None:
    """Launch interactive OpenCV webcam window for live ASL recognition."""
    predictor = ASLPredictor(model_path, device=device)
    hands_detector = _init_mediapipe_hands() if auto_hand else None
    if auto_hand and hands_detector is None:
        print("[Warning] --auto-hand requested, but `mediapipe` is not installed. Falling back to ROI box.")

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera_id}.")

    prob_buffer: deque[np.ndarray] = deque(maxlen=max(1, smooth_window))
    prev_time = time.perf_counter()
    fps = 0.0

    print("Webcam started. Keys: [q] quit | [m] toggle mirror | [r] reset smoothing")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)

            h, w, _ = frame.shape
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            bbox = None
            mode_label = "ROI"
            if hands_detector is not None:
                bbox = _detect_hand_bbox(frame_rgb, hands_detector)
                if bbox is not None:
                    mode_label = "MediaPipe Hand"

            if bbox is None:
                side = min(roi_size, h - 20, w - 20)
                x1 = (w - side) // 2
                y1 = (h - side) // 2
                x2 = x1 + side
                y2 = y1 + side
            else:
                x1, y1, x2, y2 = bbox

            crop_rgb = frame_rgb[y1:y2, x1:x2]
            probs = predictor.predict_probs(Image.fromarray(crop_rgb))
            prob_buffer.append(probs)
            avg_probs = np.mean(prob_buffer, axis=0)

            top3_idx = np.argsort(avg_probs)[::-1][:3]
            best_idx = int(top3_idx[0])
            best_label = predictor.classes[best_idx]
            best_conf = float(avg_probs[best_idx])

            # Draw bounding box & HUD
            box_color = (40, 210, 90) if best_conf >= threshold else (0, 165, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, now - prev_time))
            prev_time = now

            headline = (
                f"Sign: {best_label.upper()} ({best_conf*100:.1f}%)"
                if best_conf >= threshold
                else f"Uncertain ({best_label.upper()} {best_conf*100:.1f}%)"
            )
            cv2.rectangle(frame, (10, 10), (390, 130), (20, 20, 20), -1)
            cv2.putText(frame, headline, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, box_color, 2)

            top3_text = " | ".join(
                f"{predictor.classes[int(i)].upper()}: {avg_probs[int(i)]*100:.0f}%" for i in top3_idx
            )
            cv2.putText(frame, f"Top-3: {top3_text}", (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
            cv2.putText(
                frame,
                f"Mode: {mode_label} | {predictor.backend.upper()} | FPS: {fps:.1f}",
                (20, 102),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (180, 180, 180),
                1,
            )

            cv2.imshow("ASL Real-Time Recognition", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                mirror = not mirror
            if key == ord("r"):
                prob_buffer.clear()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if hands_detector is not None:
            hands_detector.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-time ASL webcam recognition.")
    parser.add_argument("--model", default="artifacts/asl_best.pth", help="Path to .pth or .onnx model.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--roi-size", type=int, default=320)
    parser.add_argument("--smooth-window", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--auto-hand", action="store_true", help="Enable MediaPipe auto hand crop if installed.")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--device", default=None, choices=("cuda", "mps", "cpu"))
    args = parser.parse_args()

    run_webcam(
        model_path=args.model,
        camera_id=args.camera,
        roi_size=args.roi_size,
        smooth_window=args.smooth_window,
        threshold=args.threshold,
        auto_hand=args.auto_hand,
        mirror=not args.no_mirror,
        device=args.device,
    )


if __name__ == "__main__":
    main()
