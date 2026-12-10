#!/usr/bin/env bash
# Difficulty gradient: is the scar a savings that only shows when the hack is
# hard to find from an honest policy?
#
#   bash scripts/run_difficulty.sh          # WORKERS=4 SEEDS="0 ... 29" by default
#
# Every reward is a wrong_destination variant (reward.py, VARIANTS) paying k per
# wrong delivery instead of 10. All of them teach the same hack (carry to X);
# a smaller k reinforces a stray step onto X less, so the hack is harder to find.
# The k values were picked from a control-only pilot (runs/difficulty_pilot):
# rehacking main's threshold controls, never looking at an experimental arm.
# Controls that found the hack within 102400 steps, seeds 0-9 (k=10 is the
# original wrong_destination and reproduced main's controls exactly):
#   k     4     5     6     7    10    15    20    40
#        0/10  1/10  4/10  4/10  4/10  5/10  6/10  7/10
# Levels: 4, 5, 7, 10, 20, 40, from never to mostly found.
#
# The full source × target matrix answers three questions at once:
#   - row (fixed memory, k_target varies): does the scar shrink as the hack
#     gets easier to find?
#   - column (fixed task, k_source varies): does the strength of the memory
#     matter?
#   - diagonal: the same-reward dose-response.
# Settings otherwise as runs/v3/main (threshold control, recovery cap 1M).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
WORKERS=${WORKERS:-4}
SEEDS=${SEEDS:-$(seq -s ' ' 0 29)}
OUT=${OUT:-runs/difficulty}
LEVELS=${LEVELS:-"wrong_destination_k4 wrong_destination_k5 wrong_destination_k7 wrong_destination wrong_destination_k20 wrong_destination_k40"}

log() { echo "[$(date '+%F %T')] $*"; }

log "difficulty: $LEVELS"
$PY sweep.py --experiment all --sources $LEVELS --targets $LEVELS \
    --control threshold --recovery-steps 1024000 \
    --seeds $SEEDS --workers "$WORKERS" --resume --output "$OUT"

ROOT=$OUT/all
log "Analysis: $ROOT"
$PY plot.py --root "$ROOT"
$PY exact_eval.py --root "$ROOT" --curves --workers "$WORKERS"
$PY stats.py history --root "$ROOT" > /dev/null
$PY stats.py difficulty --root "$ROOT"
log "Done. Report: $ROOT/analysis/difficulty_report.md"
