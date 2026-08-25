# How to Run This Project End-to-End

This is the single, linear walkthrough for running the entire assignment
— M1 through M5 — on a fresh checkout, in the order the assignment asks
for it. For *why* each piece is built the way it is, see the per-module
docs linked from [docs/00_overview.md](docs/00_overview.md); this document
is the *how*, not the *why*.

Total time: ~15-20 minutes locally (training is CPU, a few minutes),
plus however long you let GitHub Actions run if you push to a repo.

## 0. Prerequisites

- Python 3.11+ and `pip`
- Docker Desktop (or another Docker engine) running
- Git
- Optional, only if you want the real dataset instead of the synthetic
  one: a Kaggle account + API token (see step 1b)
- Optional, only for the CI/CD steps: a GitHub repository

```bash
git clone https://github.com/virajput/cats-vs-dogs-mlops.git
cd "cats-vs-dogs-mlops"
python -m venv .venv          # skip if .venv already exists
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Model Development & Experiment Tracking

### Code versioning
Already a git repo (`git init` was run once). Just commit as you go:
```bash
git add -A && git commit -m "your message"
```

### Get the dataset into `data/raw/{cats,dogs}/`

**Kaggle dataset:**
```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json   # from kaggle.com -> Settings -> Create New Token
chmod 600 ~/.kaggle/kaggle.json
python scripts/download_kaggle_data.py             # defaults to 2000 images/class
```
Both write into the same `data/raw/{cats,dogs}/` layout, so every step
after this one is identical regardless of which you picked.

### Pre-process: resize to 224×224 RGB + split 80/10/10
```bash
python scripts/make_dataset.py --clean
```
Writes `data/processed/{train,val,test}/{cats,dogs}/`.

### 1d. Version the dataset with DVC
```bash
dvc add data/raw data/processed
dvc push
git add data/raw.dvc data/processed.dvc
git commit -m "Version dataset with DVC"
```

### Train the baseline CNN, tracked with MLflow
```bash
python -m src.train --epochs 8 --batch-size 16 --lr 1e-3
```
Trains `SimpleCNN`, logs params/per-epoch metrics/confusion-matrix/
loss-curve to `./mlruns/`, and saves `models/baseline_cnn.pt`.

### 1f. Version the trained model
```bash
dvc add models/baseline_cnn.pt
dvc push
git add models/baseline_cnn.pt.dvc models/baseline_cnn.pt   # this repo currently commits the .pt directly too
git commit -m "Version trained baseline CNN"
```

### 1g. Inspect experiment tracking
```bash
mlflow ui --backend-store-uri file://$PWD/mlruns
```
Open `http://localhost:5000` → experiment **cats-vs-dogs-baseline-cnn**.

---

## Model Packaging & Containerization

### Run the API locally (no Docker) and verify both endpoints
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```
In another terminal:
```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -F "file=@data/processed/test/cats/cat_0000.jpg;type=image/jpeg"
```
Ctrl+C to stop.

### Build the Docker image
```bash
docker build -t cats-vs-dogs-api:latest .
```

### Run and verify the container
```bash
docker run -d --name cats-vs-dogs-api -p 8000:8000 cats-vs-dogs-api:latest
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -F "file=@data/processed/test/dogs/dog_0000.jpg;type=image/jpeg"
docker ps   # STATUS should show "healthy" after ~10-15s
docker rm -f cats-vs-dogs-api
```

**M2 checkpoint:** the image builds, and `/health` + `/predict` both return `200` from the running container.

---

## CI Pipeline for Build, Test & Image Creation

### 3a. Run unit tests locally
```bash
pytest -v      # 11 passed
```

### Push to GitHub to trigger CI
```bash
gh repo create <your-username>/cats-vs-dogs-mlops --private --source=. --remote=origin
```
On GitHub: **Settings → Actions → General → Workflow permissions** → **Read and write permissions** → Save (lets `GITHUB_TOKEN` push to GHCR).
```bash
git push -u origin main
```
This runs [.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml)'s `test` and `build-and-push` jobs.

### Watch and verify
```bash
gh run watch
```
Then on GitHub: repo → **Packages** → confirm the image with tags `latest` and `<commit-sha>`.

**M3 checkpoint:** Actions run is green, and a container image is visible under the repo's Packages tab.

---

## CD Pipeline & Deployment

### 4a. Local dry run of the deployment target
```bash
docker compose up -d --build
bash scripts/run_smoke_tests.sh
docker compose down
```
`scripts/run_smoke_tests.sh` polls `/health` then posts an image to `/predict`, exiting non-zero on any failure.

### Real CD via GitHub Actions
The `deploy` job in the same [ci-cd.yml](.github/workflows/ci-cd.yml) runs automatically after `build-and-push` on every push to `main` — nothing extra to trigger beyond the `git push` from step 3b. It pulls the freshly-pushed image, runs `docker compose up -d`, then the same smoke test.

```bash
gh run watch     # or check the Actions tab -> "deploy" job
```

**M4 checkpoint:** the `deploy` job's smoke-test step shows `PASS` for both `/health` and `/predict` (see [docs/06_cd_pipeline.md](docs/06_cd_pipeline.md) for what "deployed" means in this ephemeral-runner setup, and how to point it at a real host instead).

---

## Monitoring, Logs & Final Submission

### Generate traffic
```bash
docker compose up -d --build     # if not already running
for f in data/processed/test/cats/*.jpg; do
  curl -s -X POST http://localhost:8000/predict -F "file=@$f;type=image/jpeg" > /dev/null
done
```

### Check logs
```bash
docker logs cats-vs-dogs-api --tail 30
```

### Check metrics (both mechanisms)
```bash
curl http://localhost:8000/stats                    # in-app counters
curl http://localhost:8000/metrics | head -20        # Prometheus format
curl -s "http://localhost:9090/api/v1/query?query=up" | python3 -m json.tool   # confirm Prometheus is scraping
```

### Post-deployment performance tracking
```bash
python scripts/post_deploy_performance_check.py --host http://localhost:8000 --limit 40
mlflow ui --backend-store-uri file://$PWD/mlruns
# open http://localhost:5000 -> experiment "cats-vs-dogs-post-deployment"
```

### Tear down
```bash
docker compose down
```

**checkpoint:** `/stats` and `/metrics` return data, Prometheus shows the target as `up`, and a post-deploy MLflow run with `post_deploy_accuracy` exists.

---

