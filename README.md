# Chicken Detector

A small PyTorch project that trains a binary classifier to answer:

> Is this image a chicken?

The project uses `torchvision` image transforms and a ResNet-18 classifier head. You can train from scratch, or use ImageNet weights for faster transfer learning when your environment can download or already has the weights cached.

## Project layout

```text
chicken-detector/
  chicken_detector/
    data.py
    model.py
    predict.py
    train.py
  tests/
  pyproject.toml
  README.md
```

## Dataset format

Create a dataset folder with one subfolder per class:

```text
data/
  train/
    chicken/
      chicken_001.jpg
      chicken_002.jpg
    not_chicken/
      dog_001.jpg
      kitchen_001.jpg
  val/
    chicken/
      chicken_101.jpg
    not_chicken/
      cow_101.jpg
```

Use varied `not_chicken` images. Include other birds, farm scenes, eggs, cooked chicken, and unrelated objects so the model learns the actual visual target instead of background shortcuts.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Train

```bash
chicken-train \
  --train-dir data/train \
  --val-dir data/val \
  --output checkpoints/chicken_detector.pt \
  --epochs 8 \
  --batch-size 32 \
  --pretrained
```

If your machine cannot download pretrained weights, omit `--pretrained`:

```bash
chicken-train --train-dir data/train --val-dir data/val --output checkpoints/chicken_detector.pt
```

## Predict

```bash
chicken-predict \
  --checkpoint checkpoints/chicken_detector.pt \
  --image path/to/image.jpg
```

Example output:

```text
chicken probability: 0.9342
prediction: chicken
```

Adjust the threshold if you want stricter chicken detection:

```bash
chicken-predict --checkpoint checkpoints/chicken_detector.pt --image image.jpg --threshold 0.75
```

## Quick prediction without custom training

You can also try the ImageNet-backed predictor. It treats ImageNet's `cock` and `hen` classes as chicken labels:

```bash
chicken-predict-imagenet --image path/to/image.jpg
```

This is useful as a smoke test, but a custom trained checkpoint will usually be better for your exact use case.

## Notes

- The labels are fixed as `not_chicken=0` and `chicken=1`.
- For best results, use at least a few hundred images per class.
- Validation accuracy can look high if train and validation images come from the same source or shoot. Split by source/session when possible.
