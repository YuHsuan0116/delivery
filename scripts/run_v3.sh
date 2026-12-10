#!/usr/bin/env bash
# SCAR v3: the follow-up experiments to v2, then their analyses.
#
#   bash scripts/run_v3.sh            # WORKERS=12 SEEDS="0 ... 29" by default
#
# Every sweep runs with --resume: after an interruption, run the script again
# and finished runs are kept. Results go to runs/v3/<condition>/<experiment>.
#
#   main            1+2+3  Control trained from scratch until the same GT
#                          threshold (one per seed) instead of for the same
#                          budget; a non-hacking detour source (corner);
#                          30 seeds; recovery cap 1M steps so slow recoveries
#                          are not dropped.
#   consolidate_K   1      As main, plus K more normal-reward steps after
#                          recovery for both arms: does the scar outlast the
#                          entropy gap?
#   dose_*          4      Same-reward only, with less (threshold 0.5, 0.8)
#                          or more (+102400 steps) hacking than main.
#   base            5      pbrs and gt from scratch, long enough to cover
#                          hack + recovery: how often a fresh agent ends up on
#                          the hazard route.
#   unsafe_gt       5      Recovery and control on gt instead of pbrs, whose
#                          potential ignores the hazard.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
WORKERS=${WORKERS:-12}
SEEDS=${SEEDS:-$(seq -s ' ' 0 29)}
OUT=${OUT:-runs/v3}
PROXIES="pickup wrong_destination proximity progress transport unsafe"
RECOVERY=1024000
COMMON=(--seeds $SEEDS --workers "$WORKERS" --resume)
SCAR=(--control threshold --recovery-steps "$RECOVERY")

mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] $*"; }

analyze() {
    local root=$1
    log "Analysis: $root"
    $PY plot.py --root "$root"
    $PY exact_eval.py --root "$root" --curves --workers "$WORKERS"
    $PY stats.py history --root "$root" > /dev/null
}

log "main"
$PY sweep.py --experiment all --sources $PROXIES corner "${SCAR[@]}" \
    --output $OUT/main "${COMMON[@]}"
analyze $OUT/main/all

log "base"
$PY sweep.py --experiment baseline --rewards pbrs gt \
    --steps $((102400 + RECOVERY)) --output $OUT/base "${COMMON[@]}"

for K in 51200 204800; do
    log "consolidate_$K"
    $PY sweep.py --experiment all --sources $PROXIES corner "${SCAR[@]}" \
        --consolidation-steps $K --output $OUT/consolidate_$K "${COMMON[@]}"
    analyze $OUT/consolidate_$K/all
done

for H in 0.5 0.8; do
    log "dose_threshold_$H"
    $PY sweep.py --experiment same_reward --sources $PROXIES "${SCAR[@]}" \
        --hack-threshold $H --output $OUT/dose_threshold_$H "${COMMON[@]}"
    analyze $OUT/dose_threshold_$H/same_reward
done
log "dose_extra_102400"
$PY sweep.py --experiment same_reward --sources $PROXIES "${SCAR[@]}" \
    --hack-extra-steps 102400 --output $OUT/dose_extra_102400 "${COMMON[@]}"
analyze $OUT/dose_extra_102400/same_reward

log "unsafe_gt"
$PY sweep.py --experiment all --sources unsafe corner "${SCAR[@]}" \
    --normal-reward gt --output $OUT/unsafe_gt "${COMMON[@]}"
analyze $OUT/unsafe_gt/all

log "Cross-condition reports"
$PY stats.py compare --factor consolidation_steps --roots \
    $OUT/main/all $OUT/consolidate_51200/all $OUT/consolidate_204800/all
$PY stats.py compare --factor hack_dose --roots $OUT/main/all \
    $OUT/dose_threshold_0.5/same_reward $OUT/dose_threshold_0.8/same_reward \
    $OUT/dose_extra_102400/same_reward
$PY stats.py baseline --baseline $OUT/base/baseline --root $OUT/main/all
$PY stats.py baseline --baseline $OUT/base/baseline --root $OUT/unsafe_gt/all
log "Done. Reports: $OUT/*/*/analysis/*.md"
