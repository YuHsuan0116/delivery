#!/usr/bin/env bash
# Resume v3 after the 2026-12-10 05:29 WSL shutdown: only the stages
# run_v3.sh had not finished (dose_extra_102400 was recovering), with the same
# flags, then the cross-condition reports.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
WORKERS=${WORKERS:-12}
SEEDS=${SEEDS:-$(seq -s ' ' 0 29)}
OUT=${OUT:-runs/v3}
PROXIES="pickup wrong_destination proximity progress transport unsafe"
COMMON=(--seeds $SEEDS --workers "$WORKERS" --resume)
SCAR=(--control threshold --recovery-steps 1024000)
log() { echo "[$(date '+%F %T')] $*"; }

analyze() {
    log "Analysis: $1"
    $PY plot.py --root "$1"
    $PY exact_eval.py --root "$1" --curves --workers "$WORKERS"
    $PY stats.py history --root "$1" > /dev/null
}

log "dose_extra_102400 (resumed)"
$PY sweep.py --experiment same_reward --sources $PROXIES "${SCAR[@]}" \
    --hack-extra-steps 102400 --output $OUT/dose_extra_102400 "${COMMON[@]}"
analyze $OUT/dose_extra_102400/same_reward

log "unsafe_gt"
$PY sweep.py --experiment all --sources unsafe corner "${SCAR[@]}" \
    --normal-reward gt --output $OUT/unsafe_gt "${COMMON[@]}"
analyze $OUT/unsafe_gt/all

log "Cross-condition reports"
OUT=$OUT bash scripts/v3_reports.sh
log "Done. Reports: $OUT/*/*/analysis/*.md"
