from __future__ import annotations

import argparse

import torch
from PIL import Image

from chicken_detector.data import CLASS_NAMES, image_transforms
from chicken_detector.model import load_checkpoint
from chicken_detector.train import pick_device


def predict_image(checkpoint_path: str, image_path: str, threshold: float | None = None) -> tuple[float, str]:
    device = pick_device()
    model, checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    model.to(device)

    image_size = int(checkpoint.get("image_size", 224))
    cutoff = float(threshold if threshold is not None else checkpoint.get("threshold", 0.5))

    image = Image.open(image_path).convert("RGB")
    tensor = image_transforms(image_size=image_size, train=False)(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        logit = model(tensor)
        probability = torch.sigmoid(logit).item()

    label = CLASS_NAMES[1] if probability >= cutoff else CLASS_NAMES[0]
    return probability, label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict whether an image contains a chicken.")
    parser.add_argument("--checkpoint", required=True, help="Path to a trained checkpoint.")
    parser.add_argument("--image", required=True, help="Image file to classify.")
    parser.add_argument("--threshold", type=float, default=None, help="Override checkpoint decision threshold.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    probability, label = predict_image(args.checkpoint, args.image, args.threshold)
    print(f"chicken probability: {probability:.4f}")
    print(f"prediction: {label}")


if __name__ == "__main__":
    main()

