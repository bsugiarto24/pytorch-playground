from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn, optim
from tqdm import tqdm

from chicken_detector.data import CLASS_NAMES, make_loader
from chicken_detector.model import build_model, save_checkpoint


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: optim.Optimizer | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            probabilities = torch.sigmoid(logits)
            predictions = (probabilities >= 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.numel()
            total_loss += loss.item() * images.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def train(args: argparse.Namespace) -> None:
    device = pick_device()
    print(f"Using device: {device}")

    train_loader = make_loader(
        args.train_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        train=True,
        num_workers=args.num_workers,
    )
    val_loader = make_loader(
        args.val_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        train=False,
        num_workers=args.num_workers,
    )

    model = build_model(pretrained=args.pretrained).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_val_accuracy = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)

        print(
            f"epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        path=str(output_path),
        model=model.cpu(),
        image_size=args.image_size,
        threshold=args.threshold,
        class_names=CLASS_NAMES,
    )
    print(f"Saved best checkpoint to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a chicken image detector.")
    parser.add_argument("--train-dir", required=True, help="Training ImageFolder root.")
    parser.add_argument("--val-dir", required=True, help="Validation ImageFolder root.")
    parser.add_argument("--output", default="checkpoints/chicken_detector.pt", help="Checkpoint output path.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained ResNet-18 weights.")
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()

