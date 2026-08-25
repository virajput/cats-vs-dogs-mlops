"""Download the real Kaggle Cats-vs-Dogs dataset and lay it out to match
data/raw/{cats,dogs}/ -- the same layout produced by
scripts/generate_synthetic_data.py -- so it's a drop-in replacement.

Requires Kaggle API credentials: place kaggle.json (from
kaggle.com -> Account -> Create New API Token) at ~/.kaggle/kaggle.json,
or set KAGGLE_USERNAME / KAGGLE_KEY environment variables.

Default dataset: "bhavikjikadara/dog-and-cat-classification-dataset" (a plain Kaggle dataset, not a
competition, so no separate rules-acceptance step is needed). Its native
layout is training_set/{cats,dogs} and test_set/{cats,dogs}; this script
merges both into data/raw/{cats,dogs} and (optionally) subsamples so the
rest of the pipeline (which does its own train/val/test split in
scripts/make_dataset.py) stays fast on a laptop.

Usage:
    python scripts/download_kaggle_data.py --limit-per-class 2000
"""
import argparse
import shutil
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DOWNLOAD_DIR = PROJECT_ROOT / "data" / ".kaggle_download"

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def download(dataset: str) -> None:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise SystemExit(
            "The 'kaggle' package is not installed. Run: pip install -r requirements.txt"
        ) from exc

    api = KaggleApi()
    api.authenticate()  # reads ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Kaggle dataset '{dataset}' ...")
    api.dataset_download_files(dataset, path=str(DOWNLOAD_DIR), unzip=False)

    zips = list(DOWNLOAD_DIR.glob("*.zip"))
    if not zips:
        raise SystemExit("No zip file downloaded from Kaggle.")
    with zipfile.ZipFile(zips[0]) as zf:
        zf.extractall(DOWNLOAD_DIR)
    print(f"Extracted to {DOWNLOAD_DIR}")


def collect_and_copy(limit_per_class: int | None) -> None:
    for label in ("cats", "dogs"):
        (RAW_DIR / label).mkdir(parents=True, exist_ok=True)

    counts = {"cats": 0, "dogs": 0}
    # Search recursively for files sitting in any directory literally named
    # "cats"/"cat"/"dogs"/"dog" -- robust to the exact zip layout Kaggle ships.
    for label, aliases in (("cats", {"cat", "cats"}), ("dogs", {"dog", "dogs"})):
        candidates = [
            p
            for p in DOWNLOAD_DIR.rglob("*")
            if p.suffix.lower() in IMAGE_EXTS and p.parent.name.lower() in aliases
        ]
        candidates.sort()
        if limit_per_class:
            candidates = candidates[:limit_per_class]
        for src in candidates:
            dst = RAW_DIR / label / f"{label[:-1]}_{counts[label]:05d}{src.suffix.lower()}"
            shutil.copyfile(src, dst)
            counts[label] += 1
        print(f"Copied {counts[label]} '{label}' images into {RAW_DIR / label}")

    if counts["cats"] == 0 or counts["dogs"] == 0:
        raise SystemExit(
            "Could not find cat/dog images in the downloaded archive. "
            "Inspect data/.kaggle_download/ and adjust the folder-name "
            "matching in collect_and_copy()."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    #parser.add_argument("--dataset", default="tongpython/cat-and-dog")
    parser.add_argument("--dataset", default="bhavikjikadara/dog-and-cat-classification-dataset")
    parser.add_argument(
        "--limit-per-class",
        type=int,
        default=2000,
        help="Cap images per class to keep local training fast (default: 2000). Use 0 for no limit.",
    )
    parser.add_argument(
        "--keep-download-cache",
        action="store_true",
        help="Keep data/.kaggle_download/ after copying (default: delete it).",
    )
    args = parser.parse_args()

    download(args.dataset)
    collect_and_copy(args.limit_per_class or None)

    if not args.keep_download_cache:
        shutil.rmtree(DOWNLOAD_DIR, ignore_errors=True)

    print("Done. Real Kaggle images are now in data/raw/cats and data/raw/dogs.")
    print("Next: re-run scripts/make_dataset.py and re-train (src/train.py).")


if __name__ == "__main__":
    main()
