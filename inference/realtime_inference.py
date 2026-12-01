"""
Real-time inference for a video file: same preprocessing as training, display
Real/Fake (+ optional Grad-CAM).
Run from project root:
    python -m inference.realtime_inference --video path/to/video.mp4
"""

import argparse
import os
import sys

import cv2
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from inference.predict import get_transform, load_model, predict, preprocess_image

INFERENCE_EVERY = 3


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _optional_gradcam(model, frame_bgr, tensor, device):
    try:
        from explainability.gradcam import generate_gradcam
        from explainability.heatmap_utils import overlay_heatmap
        t = tensor.clone().detach().to(device).requires_grad_(True)
        heatmap = generate_gradcam(model, t, target_layer=model.backbone.features[-1])
        return overlay_heatmap(heatmap, frame_bgr.copy(), alpha=0.5)
    except Exception:
        return frame_bgr


def run_realtime(video_path: str, model_path="saved_models/best_model.pth", show_gradcam=False):
    """Analyze a video file frame by frame and show the live OpenCV preview."""
    device = _get_device()
    print(f"Using device: {device}")
    model, device = load_model(model_path, device)
    transform = get_transform()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video source: {video_path}")
        return

    label, confidence = "...", 0.0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % INFERENCE_EVERY == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor = preprocess_image(frame_rgb, transform)

            with torch.no_grad():
                label, confidence = predict(model, tensor, device)

            if show_gradcam:
                frame = _optional_gradcam(model, frame, tensor, device)

        text = f"{label} ({confidence:.2f})"
        color = (0, 255, 0) if label == "Real" else (0, 0, 255)
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"Frame {frame_idx}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("DeepShield – press Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time deepfake detection for video files")
    parser.add_argument("--video", required=True, type=str, help="Path to the video file")
    parser.add_argument("--model", type=str, default="saved_models/best_model.pth", help="Path to model checkpoint")
    parser.add_argument("--gradcam", action="store_true", help="Show Grad-CAM overlay on frame")
    args = parser.parse_args()
    run_realtime(video_path=args.video, model_path=args.model, show_gradcam=args.gradcam)
