"""Train and compare YOLOv8n baseline and a hook-based YOLOv8n+CBAM variant.

Run on a GPU runtime when possible:
    pip install -r requirements.txt
    python train.py
"""
from __future__ import annotations

import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.modules import C2f

SEED = 42
DATA = "coco8.yaml"
IMG_SIZE = 640
EPOCHS = 30
BATCH = 8
WORKERS = 2
PROJECT = "runs"
DEVICE = 0 if torch.cuda.is_available() else "cpu"


class CBAM(nn.Module):
    """Channel + spatial attention for 2D feature maps."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(
            2, 1, kernel_size, padding=kernel_size // 2, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channel = torch.sigmoid(
            self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        )
        x = x * channel
        spatial = torch.cat(
            [torch.mean(x, dim=1, keepdim=True), torch.max(x, dim=1, keepdim=True)[0]],
            dim=1,
        )
        return x * torch.sigmoid(self.spatial(spatial))


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def attach_cbam(model: YOLO, max_blocks: int = 3) -> int:
    """Attach trainable CBAM modules to the first C2f blocks in the backbone."""
    count = 0
    for module in model.model.modules():
        if isinstance(module, C2f) and count < max_blocks:
            channels = module.cv2.conv.out_channels
            attention = CBAM(channels)
            module.add_module("attention_cbam", attention)
            original_forward = module.forward

            def wrapped_forward(x, _original=original_forward, _attention=attention):
                return _attention(_original(x))

            module.forward = wrapped_forward
            count += 1
    if count == 0:
        raise RuntimeError("No C2f modules found; check the installed Ultralytics version.")
    return count


def extract_metrics(metrics) -> dict[str, float]:
    box = metrics.box
    return {
        "Precision": float(box.mp),
        "Recall": float(box.mr),
        "mAP@0.5": float(box.map50),
        "mAP@0.5:0.95": float(box.map),
    }


def count_parameters(model: YOLO) -> int:
    return sum(parameter.numel() for parameter in model.model.parameters())


def measure_fps(model: YOLO, source: str, max_images: int = 30, warmup: int = 5) -> float:
    from ultralytics.data.utils import check_det_dataset

    dataset = check_det_dataset(DATA)
    val_dir = Path(dataset["path"]) / dataset["val"]
    images = sorted(val_dir.rglob("*.jpg")) + sorted(val_dir.rglob("*.png"))
    images = images[:max_images]
    if not images:
        raise FileNotFoundError(f"No validation images found under {val_dir}")

    for image in images[: min(warmup, len(images))]:
        model.predict(source=str(image), imgsz=IMG_SIZE, device=DEVICE, verbose=False)
    if torch.cuda.is_available() and DEVICE != "cpu":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for image in images:
        model.predict(source=str(image), imgsz=IMG_SIZE, device=DEVICE, verbose=False)
    if torch.cuda.is_available() and DEVICE != "cpu":
        torch.cuda.synchronize()
    return len(images) / (time.perf_counter() - start)


def main() -> None:
    set_seed()
    Path(PROJECT).mkdir(exist_ok=True)

    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("Training baseline YOLOv8n...")
    baseline = YOLO("yolov8n.pt")
    baseline.train(
        data=DATA, epochs=EPOCHS, imgsz=IMG_SIZE, batch=BATCH,
        workers=WORKERS, seed=SEED, deterministic=True, device=DEVICE,
        optimizer="SGD", lr0=0.01, momentum=0.937,
        project=PROJECT, name="baseline_yolov8n", exist_ok=True,
        pretrained=True, plots=True, verbose=True,
    )
    baseline_weights = Path(PROJECT) / "baseline_yolov8n" / "weights" / "best.pt"
    baseline_eval = YOLO(str(baseline_weights)).val(
        data=DATA, imgsz=IMG_SIZE, batch=BATCH, device=DEVICE, plots=True
    )

    print("Training YOLOv8n + CBAM...")
    modified = YOLO("yolov8n.pt")
    inserted = attach_cbam(modified, max_blocks=3)
    print(f"CBAM attached to {inserted} C2f blocks.")
    modified.train(
        data=DATA, epochs=EPOCHS, imgsz=IMG_SIZE, batch=BATCH,
        workers=WORKERS, seed=SEED, deterministic=True, device=DEVICE,
        optimizer="SGD", lr0=0.01, momentum=0.937,
        project=PROJECT, name="modified_yolov8n_cbam", exist_ok=True,
        pretrained=True, plots=True, verbose=True,
    )
    modified_weights = Path(PROJECT) / "modified_yolov8n_cbam" / "weights" / "best.pt"

    # Evaluate the baseline from its saved checkpoint. The modified model's
    # architecture includes runtime forward wrappers; evaluate that live object
    # in the same process rather than assuming the wrapper is reconstructed
    # automatically from a standard YOLO checkpoint.
    modified_eval = modified.val(data=DATA, imgsz=IMG_SIZE, batch=BATCH, device=DEVICE, plots=True)

    rows = [
        {
            "Model": "YOLOv8n baseline",
            **extract_metrics(baseline_eval),
            "Parameters": count_parameters(YOLO(str(baseline_weights))),
            "FPS": measure_fps(YOLO(str(baseline_weights)), DATA),
        },
        {
            "Model": "YOLOv8n + CBAM",
            **extract_metrics(modified_eval),
            "Parameters": count_parameters(modified),
            "FPS": measure_fps(modified, DATA),
        },
    ]
    output = Path(PROJECT) / "comparison_results.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nComparison results:")
    for row in rows:
        print(row)
    print(f"Saved: {output.resolve()}")
    print(f"Baseline weights: {baseline_weights}")
    print(f"Modified weights: {modified_weights}")


if __name__ == "__main__":
    main()
