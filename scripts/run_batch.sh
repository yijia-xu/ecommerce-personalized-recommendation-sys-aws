#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 7 ]; then
  echo "Usage: bash scripts/run_batch.sh REVIEWS PRODUCTS UNIT VALIDATION_START TEST_START OUTPUT VERSION" >&2
  exit 2
fi

python -m recsys.pipeline \
  --reviews "$1" \
  --products "$2" \
  --timestamp-unit "$3" \
  --validation-start "$4" \
  --test-start "$5" \
  --output "$6" \
  --model-version "$7"
