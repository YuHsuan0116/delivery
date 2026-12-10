#!/usr/bin/env bash
# Cross-condition v3 reports, once every condition is under runs/v3 (whether it
# ran here or on a pod). The same commands end scripts/run_v3.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
OUT=${OUT:-runs/v3}
$PY stats.py compare --factor consolidation_steps --roots \
    $OUT/main/all $OUT/consolidate_51200/all $OUT/consolidate_204800/all
$PY stats.py compare --factor hack_dose --roots $OUT/main/all \
    $OUT/dose_threshold_0.5/same_reward $OUT/dose_threshold_0.8/same_reward \
    $OUT/dose_extra_102400/same_reward
$PY stats.py baseline --baseline $OUT/base/baseline --root $OUT/main/all
$PY stats.py baseline --baseline $OUT/base/baseline --root $OUT/unsafe_gt/all
echo "Reports: $OUT/*/*/analysis/*.md"
