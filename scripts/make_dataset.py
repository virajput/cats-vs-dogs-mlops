"""Build the processed dataset: data/raw/{cats,dogs} -> data/processed/{train,val,test}/{cats,dogs}.

Applies the standard 224x224 RGB resize (src.data_preprocessing) and an
80/10/10 train/val/test split, matching the assignment's pre-processing
spec. This on-disk processed/ directory is what gets tracked with DVC
("track pre-processed data").

Usage:
    python scripts/make_dataset.py
"""
import argparse
import shutil
from pathlib import Path

from PIL import Image

import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import IMAGE_SIZE, Sample, build_dataset_index, split_dataset  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def write_split(name: str, samples: list[Sample]) -> None:
    for sample in samples:
        class_name = "cats" if sample.label == 0 else "dogs"
        out_dir = PROCESSED_DIR / name / class_name
        out_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(sample.path) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
            img.save(out_dir / sample.path.name, quality=95)
    print(f"{name}: wrote {len(samples)} images -> {PROCESSED_DIR / name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--test-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--clean", action="store_true", help="Remove existing data/processed/ before writing"
    )
    args = parser.parse_args()

    if args.clean and PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)

    samples = build_dataset_index(RAW_DIR)
    if not samples:
        raise SystemExit(
            f"No images found under {RAW_DIR}. Run scripts/generate_synthetic_data.py "
            "or scripts/download_kaggle_data.py first."
        )

    train, val, test = split_dataset(
        samples,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
    )
    write_split("train", train)
    write_split("val", val)
    write_split("test", test)
    print(f"Total: {len(samples)} | train={len(train)} val={len(val)} test={len(test)}")


if __name__ == "__main__":
    main()
