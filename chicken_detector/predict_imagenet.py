from __future__ import annotations

import argparse

import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

from chicken_detector.train import pick_device

CHICKEN_IMAGENET_LABELS = {"cock", "hen"}


def predict_with_imagenet(image_path: str, threshold: float = 0.25) -> tuple[float, str, list[tuple[str, float]]]:
    device = pick_device()
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights).to(device)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    tensor = weights.transforms()(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        probabilities = model(tensor).softmax(dim=1).squeeze(0)

    categories = weights.meta["categories"]
    chicken_probability = sum(
        probabilities[index].item()
        for index, category in enumerate(categories)
        if category in CHICKEN_IMAGENET_LABELS
    )
    top_indices = probabilities.topk(5).indices.tolist()
    top_predictions = [(categories[index], probabilities[index].item()) for index in top_indices]
    label = "chicken" if chicken_probability >= threshold else "not_chicken"
    return chicken_probability, label, top_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict chicken/not_chicken using ImageNet pretrained ResNet-18 labels."
    )
    parser.add_argument("--image", required=True, help="Image file to classify.")
    parser.add_argument("--threshold", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    probability, label, top_predictions = predict_with_imagenet(args.image, args.threshold)
    print(f"ImageNet chicken probability: {probability:.4f}")
    print(f"prediction: {label}")
    print("top ImageNet labels:")
    for category, score in top_predictions:
        print(f"  {category}: {score:.4f}")


if __name__ == "__main__":
    main()
