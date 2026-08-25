#!/usr/bin/env bash
# Post-deploy smoke test (M4): hits /health, then /predict with a small
# generated sample image. Exits non-zero on any failure so the CD pipeline
# fails the run (per the assignment's "fail the pipeline if smoke tests
# fail" requirement).
set -euo pipefail

HOST="${SMOKE_TEST_HOST:-http://localhost:8000}"
MAX_RETRIES="${SMOKE_TEST_RETRIES:-15}"
SLEEP_SECONDS="${SMOKE_TEST_SLEEP:-2}"
SAMPLE_IMAGE="${SMOKE_TEST_SAMPLE_IMAGE:-}"

echo "== Smoke test: waiting for ${HOST}/health =="
attempt=0
until curl -fsS "${HOST}/health" > /tmp/smoke_health_response.json 2>/dev/null; do
  attempt=$((attempt + 1))
  if [ "${attempt}" -ge "${MAX_RETRIES}" ]; then
    echo "FAIL: ${HOST}/health did not become ready after ${MAX_RETRIES} attempts"
    exit 1
  fi
  echo "  not ready yet (attempt ${attempt}/${MAX_RETRIES}), retrying in ${SLEEP_SECONDS}s..."
  sleep "${SLEEP_SECONDS}"
done

if ! grep -q '"status":"ok"' /tmp/smoke_health_response.json 2>/dev/null && \
   ! grep -q '"status": *"ok"' /tmp/smoke_health_response.json 2>/dev/null; then
  echo "FAIL: /health did not report status=ok. Response was:"
  cat /tmp/smoke_health_response.json
  exit 1
fi
echo "PASS: /health is ok"

echo "== Smoke test: POST /predict =="
if [ -z "${SAMPLE_IMAGE}" ]; then
  SAMPLE_IMAGE="/tmp/smoke_test_sample.jpg"
  python3 - "${SAMPLE_IMAGE}" <<'PY'
import sys
from PIL import Image
Image.new("RGB", (224, 224), color=(100, 150, 200)).save(sys.argv[1])
PY
fi

HTTP_CODE=$(curl -s -o /tmp/smoke_predict_response.json -w "%{http_code}" \
  -X POST "${HOST}/predict" -F "file=@${SAMPLE_IMAGE};type=image/jpeg")

if [ "${HTTP_CODE}" != "200" ]; then
  echo "FAIL: /predict returned HTTP ${HTTP_CODE}. Response was:"
  cat /tmp/smoke_predict_response.json
  exit 1
fi

if ! grep -q '"label"' /tmp/smoke_predict_response.json; then
  echo "FAIL: /predict response missing 'label' field. Response was:"
  cat /tmp/smoke_predict_response.json
  exit 1
fi
echo "PASS: /predict returned $(cat /tmp/smoke_predict_response.json)"

echo "== All smoke tests passed =="
