"""Generate a small synthetic Cats-vs-Dogs image set.

Why this exists
----------------
The assignment's real dataset is the Kaggle "Cats and Dogs" dataset, but
downloading it requires Kaggle API credentials (kaggle.json) which are not
available on this machine. To keep the *entire* MLOps pipeline (versioning,
training, tracking, packaging, CI/CD, monitoring) runnable end-to-end without
that dependency, this script synthesizes a small, learnable proxy dataset:

  - "cat" images: a light-colored circular blob on a randomly colored
    background (+ noise).
  - "dog" images: a light-colored rectangular blob on a randomly colored
    background (+ noise).

The shapes are randomized in position/size/color/rotation-jitter so the task
is non-trivial but a small CNN can still learn the circle-vs-rectangle
signal. This is a stand-in only -- see scripts/download_kaggle_data.py for
downloading the real Kaggle dataset once credentials are available; it
writes to the same data/raw/{cats,dogs} layout so the rest of the pipeline
(preprocessing, training, DVC tracking) needs no changes.

Usage:
    python scripts/generate_synthetic_data.py --count-per-class 300
"""
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def _random_background(size: int, rng: random.Random) -> Image.Image:
    base_color = tuple(rng.randint(20, 200) for _ in range(3))
    img = Image.new("RGB", (size, size), base_color)
    noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).integers(
        0, 40, (size, size, 3), dtype=np.uint8
    )
    arr = np.array(img).astype(np.int16) + noise
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def make_cat_image(size: int, rng: random.Random) -> Image.Image:
    """Cat proxy: circular blob (~ round face/ears silhouette)."""
    img = _random_background(size, rng)
    draw = ImageDraw.Draw(img)
    r = rng.uniform(0.25, 0.4) * size
    cx = rng.uniform(0.35, 0.65) * size
    cy = rng.uniform(0.35, 0.65) * size
    color = tuple(rng.randint(150, 255) for _ in range(3))
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
    # two small triangular "ears"
    ear_h = r * 0.6
    for sign in (-1, 1):
        ex = cx + sign * r * 0.6
        draw.polygon(
            [
                (ex, cy - r * 0.8),
                (ex + sign * r * 0.4, cy - r * 1.4 - ear_h * 0.3),
                (ex + sign * r * 0.9, cy - r * 0.6),
            ],
            fill=color,
        )
    return img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0, 1.2)))


def make_dog_image(size: int, rng: random.Random) -> Image.Image:
    """Dog proxy: rectangular blob (~ elongated snout/body silhouette)."""
    img = _random_background(size, rng)
    draw = ImageDraw.Draw(img)
    w = rng.uniform(0.35, 0.55) * size
    h = rng.uniform(0.25, 0.45) * size
    cx = rng.uniform(0.35, 0.65) * size
    cy = rng.uniform(0.35, 0.65) * size
    color = tuple(rng.randint(100, 220) for _ in range(3))
    draw.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], fill=color)
    # floppy "ear" rectangle on one side
    ear_w, ear_h = w * 0.25, h * 0.7
    draw.rectangle(
        [cx - w / 2 - ear_w, cy - h / 2, cx - w / 2, cy - h / 2 + ear_h],
        fill=color,
    )
    return img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0, 1.2)))


def generate(count_per_class: int, seed: int, min_size: int, max_size: int) -> None:
    rng = random.Random(seed)
    for label, make_fn in (("cats", make_cat_image), ("dogs", make_dog_image)):
        out_dir = RAW_DIR / label
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count_per_class):
            size = rng.randint(min_size, max_size)
            img = make_fn(size, rng)
            img.save(out_dir / f"{label[:-1]}_{i:04d}.jpg", quality=90)
        print(f"Wrote {count_per_class} images to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count-per-class", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-size", type=int, default=200)
    parser.add_argument("--max-size", type=int, default=320)
    args = parser.parse_args()
    generate(args.count_per_class, args.seed, args.min_size, args.max_size)


if __name__ == "__main__":
    main()
