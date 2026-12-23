#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${POORIA_VISION_PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON="$ROOT/.venv/bin/python"
  elif [[ -x "/tmp/pv-venv/bin/python" ]]; then
    PYTHON="/tmp/pv-venv/bin/python"
  else
    PYTHON="python3"
  fi
fi
export POORIA_VISION_PYTHON="$PYTHON"

POORIA_ONLY=0
if [[ "${1:-}" == "--pooria-only" ]]; then
  POORIA_ONLY=1
fi

echo "==> Generating deterministic real fixtures"
"$PYTHON" scripts/generate_fixtures.py tests/fixtures

if [[ "$POORIA_ONLY" -eq 0 ]]; then
  echo "==> Running Python/OpenCV/ONNX backend unit + integration tests"
  "$PYTHON" -m unittest discover -s tests -p "test_*.py" -v
fi

echo "==> Checking all POORIA Vision modules"
for mod in modules/*.por; do
  ./pooria-vision check "$mod"
done

echo "==> Running POORIA Vision end-to-end test suites"
for suite in tests/vision_core_test.por tests/vision_track_test.por tests/vision_scan_test.por tests/vision_ml_test.por; do
  echo "--- $suite ---"
  ./pooria-vision run "$suite"
done

echo "==> Smoke-running all 4 examples"
for ex in image_processing document_scanner gesture_tracking object_detection; do
  echo "--- examples/$ex/main.por ---"
  ./pooria-vision run "examples/$ex/main.por"
done

echo "==> ALL POORIA VISION TESTS PASSED"
