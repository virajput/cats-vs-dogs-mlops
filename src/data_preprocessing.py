"""Data pre-processing utilities shared by training, inference, and tests.

Keeping these as plain functions (rather than baked into a training script)
is what lets the same resize/normalize logic be:
  - unit-tested directly (tests/test_data_preprocessing.py),
  - reused by the FastAPI /predict endpoint (api/main.py) so training and
    serving can never drift apart, and
  - reused by scripts/make_dataset.py to build the on-disk processed split.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

IMAGE_SIZE = 224  # standard input size for CNNs, per assignment spec
CLASSES = ["cats", "dogs"]  # index 0 = cat, index 1 = dog


def resize_and_normalize(image: Image.Image, size: int = IMAGE_SIZE) -> np.ndarray:
    """Core pre-processing function (unit-tested).

    Converts an arbitrary-size image to a (size, size, 3) float32 array in
    RGB with pixel values scaled to [0, 1].
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize((size, size), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return arr


def load_and_preprocess(path: str | Path, size: int = IMAGE_SIZE) -> np.ndarray:
    """Load an image file from disk and apply resize_and_normalize."""
    with Image.open(path) as img:
        return resize_and_normalize(img, size=size)


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int  # 0 = cat, 1 = dog


def build_dataset_index(raw_dir: str | Path) -> list[Sample]:
    """Scan data/raw/{cats,dogs} and return a labeled file list."""
    raw_dir = Path(raw_dir)
    samples: list[Sample] = []
    for label_idx, class_name in enumerate(CLASSES):
        class_dir = raw_dir / class_name
        if not class_dir.exists():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                samples.append(Sample(path=path, label=label_idx))
    return samples


def split_dataset(
    samples: Iterable[Sample],
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Deterministically split samples into train/val/test (default 80/10/10).

    Splits within each class separately so class balance is preserved in
    every split.
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6, "fractions must sum to 1"

    by_class: dict[int, list[Sample]] = {}
    for s in samples:
        by_class.setdefault(s.label, []).append(s)

    rng = random.Random(seed)
    train, val, test = [], [], []
    for label, items in by_class.items():
        items = items.copy()
        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * train_frac))
        n_val = int(round(n * val_frac))
        train.extend(items[:n_train])
        val.extend(items[n_train : n_train + n_val])
        test.extend(items[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test
