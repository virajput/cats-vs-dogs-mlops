"""Model performance tracking, post-deployment (M5, task 2).

Sends a batch of held-out test images (data/processed/test, which has
known true labels) to a *running* inference API's /predict endpoint,
compares predictions to ground truth, and logs an accuracy report -- both
to stdout/JSON and as a new MLflow run, so post-deployment quality is
tracked in the same place as training-time metrics.

This simulates "collect a small batch of real or simulated requests and
true labels" against the live deployed service, rather than re-running the
model in-process.

Usage:
    python scripts/post_deploy_performance_check.py --host http://localhost:8000 --limit 40
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlflow
import requests
from sklearn.metrics import accuracy_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import build_dataset_index  # noqa: E402

TEST_DIR = PROJECT_ROOT / "data" / "processed" / "test"
REPORT_PATH = PROJECT_ROOT / "models" / "training_artifacts" / "post_deploy_report.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="http://localhost:8000")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()

    samples = build_dataset_index(TEST_DIR)[: args.limit]
    if not samples:
        raise SystemExit(f"No test images found in {TEST_DIR}. Run scripts/make_dataset.py first.")

    y_true, y_pred, latencies = [], [], []
    label_to_idx = {"cat": 0, "dog": 1}

    for sample in samples:
        with open(sample.path, "rb") as f:
            files = {"file": (sample.path.name, f, "image/jpeg")}
            start = time.perf_counter()
            resp = requests.post(f"{args.host}/predict", files=files, timeout=args.timeout)
            latencies.append((time.perf_counter() - start) * 1000)
        resp.raise_for_status()
        pred_label = resp.json()["label"]
        y_true.append(sample.label)
        y_pred.append(label_to_idx[pred_label])

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    avg_latency = sum(latencies) / len(latencies)

    report = {
        "n_samples": len(samples),
        "accuracy": acc,
        "confusion_matrix": cm,
        "avg_latency_ms": avg_latency,
        "host": args.host,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))

    mlflow.set_tracking_uri(f"file://{PROJECT_ROOT / 'mlruns'}")
    mlflow.set_experiment("cats-vs-dogs-post-deployment")
    with mlflow.start_run(run_name="post_deploy_eval"):
        mlflow.log_params({"host": args.host, "n_samples": len(samples)})
        mlflow.log_metrics({"post_deploy_accuracy": acc, "post_deploy_avg_latency_ms": avg_latency})
        mlflow.log_artifact(str(REPORT_PATH))

    print(f"\nReport written to {REPORT_PATH} and logged to MLflow.")


if __name__ == "__main__":
    main()
