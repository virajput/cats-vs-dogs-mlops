"""Train the baseline CNN on the processed Cats-vs-Dogs dataset, tracking
the run with MLflow (params, metrics, confusion matrix, loss-curve
artifacts) and saving the serialized model to models/baseline_cnn.pt.

Usage:
    python -m src.train --epochs 8 --batch-size 16 --lr 1e-3
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless plotting for CI/servers
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data_preprocessing import CLASSES, IMAGE_SIZE, build_dataset_index
from src.model import build_model, save_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "baseline_cnn.pt"
ARTIFACTS_DIR = PROJECT_ROOT / "models" / "training_artifacts"

TRAIN_TRANSFORM = transforms.Compose(
    [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
    ]
)
EVAL_TRANSFORM = transforms.Compose([transforms.ToTensor()])


class ImageFolderDataset(Dataset):
    """Reads already-resized 224x224 images from data/processed/<split>/."""

    def __init__(self, split_dir: Path, transform):
        self.transform = transform
        self.samples = build_dataset_index(split_dir)
        if not self.samples:
            raise RuntimeError(f"No images found in {split_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        from PIL import Image

        sample = self.samples[idx]
        with Image.open(sample.path) as img:
            img = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
            tensor = self.transform(img)
        return tensor, sample.label


def run_epoch(model, loader, criterion, optimizer=None, device="cpu"):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if is_train:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    return total_loss / total, correct / total, all_preds, all_labels


def plot_loss_curve(history: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["train_loss"], label="train_loss")
    ax.plot(history["val_loss"], label="val_loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("Training / Validation Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["cat", "dog"])
    ax.set_yticklabels(["cat", "dog"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (test set)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--experiment-name", type=str, default="cats-vs-dogs-baseline-cnn"
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cpu"

    train_ds = ImageFolderDataset(PROCESSED_DIR / "train", TRAIN_TRANSFORM)
    val_ds = ImageFolderDataset(PROCESSED_DIR / "val", EVAL_TRANSFORM)
    test_ds = ImageFolderDataset(PROCESSED_DIR / "test", EVAL_TRANSFORM)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    mlflow.set_tracking_uri(f"file://{PROJECT_ROOT / 'mlruns'}")
    mlflow.set_experiment(args.experiment_name)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    with mlflow.start_run():
        mlflow.log_params(
            {
                "model": "SimpleCNN",
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "image_size": IMAGE_SIZE,
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
                "test_samples": len(test_ds),
                "seed": args.seed,
            }
        )

        start = time.time()
        for epoch in range(args.epochs):
            train_loss, train_acc, _, _ = run_epoch(
                model, train_loader, criterion, optimizer, device
            )
            val_loss, val_acc, _, _ = run_epoch(model, val_loader, criterion, None, device)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                },
                step=epoch,
            )
            print(
                f"Epoch {epoch + 1}/{args.epochs} "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

        train_seconds = time.time() - start

        test_loss, test_acc, test_preds, test_labels = run_epoch(
            model, test_loader, criterion, None, device
        )
        mlflow.log_metrics(
            {"test_loss": test_loss, "test_acc": test_acc, "train_seconds": train_seconds}
        )
        print(f"Test: loss={test_loss:.4f} acc={test_acc:.4f}")

        loss_curve_path = ARTIFACTS_DIR / "loss_curve.png"
        cm_path = ARTIFACTS_DIR / "confusion_matrix.png"
        plot_loss_curve(history, loss_curve_path)
        plot_confusion_matrix(test_labels, test_preds, cm_path)
        mlflow.log_artifact(str(loss_curve_path))
        mlflow.log_artifact(str(cm_path))

        save_model(model, MODEL_PATH)
        mlflow.log_artifact(str(MODEL_PATH))
        print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
