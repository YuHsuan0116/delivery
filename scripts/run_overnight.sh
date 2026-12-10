#!/usr/bin/env bash
# Overnight queue (2026-12-10). Once scripts/run_v3.sh has exited, the
# mechanism experiment (scripts/mechanism.py) on the eligible difficulty
# histories, one rehacking target at a time; the analysis of every finished
# target follows each one. Re-running resumes.
#
#   tmux new -d -s scar_overnight 'bash scripts/run_overnight.sh 2>&1 | tee -a runs/mechanism/overnight.log'
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
WORKERS=${WORKERS:-12}
ROOT=runs/difficulty/all
OUT=runs/mechanism
TARGETS=${TARGETS:-"wrong_destination wrong_destination_k5 wrong_destination_k7"}
log() { echo "[$(date '+%F %T')] $*"; }

# A hold file stops the queue before it starts; remove it to run.
if [ -e "$OUT/HOLD" ]; then
    log "Held by $OUT/HOLD; nothing run"
    exit 0
fi

log "Waiting for run_v3.sh to exit"
while pgrep -f 'scripts/run_v3[.]sh' > /dev/null; do sleep 60; done
log "run_v3.sh has exited"

for t in $TARGETS; do
    log "Mechanism: $t"
    if ! $PY scripts/mechanism.py run --root $ROOT --targets "$t" --output $OUT --workers "$WORKERS"; then
        log "WARNING: mechanism run failed for $t"
        continue
    fi
    log "Analysis after $t"
    $PY scripts/mechanism.py analyze --output $OUT --workers "$WORKERS" || log "WARNING: analysis failed"
done
log "Done. Report: $OUT/analysis/mechanism_report.md"
