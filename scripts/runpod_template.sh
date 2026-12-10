#!/usr/bin/env bash
# SCAR experiments on a RunPod pod. Self-contained: the project code is
# appended to this file as a base64 tarball (built by scripts/build_runpod.sh
# from the working tree on __BUILD_DATE__).
#
#   tmux new -s scar 'bash runpod_v3.sh 2>&1 | tee runpod.log'
#   STAGES="dose_threshold_0.5 unsafe_gt" bash runpod_v3.sh
#   WORKERS=24 bash runpod_v3.sh
#
# Stages (flags identical to scripts/run_v3.sh and scripts/run_difficulty.sh):
#   main  base  consolidate_<K>  dose_threshold_<H>  dose_extra_<STEPS>
#   unsafe_gt  difficulty
# The default runs the v3 conditions not yet finished locally.
#
# Training is CPU-only with one thread per worker, so a CPU pod is enough; a
# GPU is not used. WORKERS defaults to the pod's CPU quota, capped so that each
# worker has 0.7 GB of memory. Every sweep uses --resume: after an
# interruption, run the same command again and finished runs are kept.
#
# Output: $WORKDIR/runs/..., and per stage out/<stage>_light.tar.gz without
# checkpoints, enough for the reports (FULL_ARCHIVE=1 adds <stage>_full.tar.gz
# with them). Back home: extract the archives from the project root, then run
# scripts/v3_reports.sh.
set -euo pipefail

WORKDIR=${WORKDIR:-/workspace/delivery}
VENV=${VENV:-$HOME/.venvs/delivery}
STAGES=${STAGES:-"consolidate_204800 dose_threshold_0.5 dose_threshold_0.8 dose_extra_102400 unsafe_gt"}
SEEDS=${SEEDS:-$(seq -s ' ' 0 29)}
FULL_ARCHIVE=${FULL_ARCHIVE:-0}
# Appended to every sweep, for smoke tests (later flags win).
EXTRA_ARGS=${EXTRA_ARGS:-}
SELF=$(readlink -f "$0")

log() { echo "[$(date '+%F %T')] $*"; }

cpu_quota() {
    local q p
    if [ -r /sys/fs/cgroup/cpu.max ]; then
        read -r q p < /sys/fs/cgroup/cpu.max
        if [ "$q" != max ]; then echo $(( (q + p - 1) / p )); return; fi
    fi
    if [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
        q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)
        p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
        if [ "$q" -gt 0 ]; then echo $(( (q + p - 1) / p )); return; fi
    fi
    nproc
}

memory_mb() {
    local limit avail
    avail=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
    for f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do
        if [ -r "$f" ]; then
            limit=$(cat "$f")
            if [ "$limit" != max ] && [ $(( limit / 1048576 )) -lt "$avail" ]; then
                avail=$(( limit / 1048576 ))
            fi
        fi
    done
    echo "$avail"
}

default_workers() {
    local cpus by_memory
    cpus=$(cpu_quota)
    by_memory=$(( $(memory_mb) / 700 ))
    local n=$(( cpus < by_memory ? cpus : by_memory ))
    echo $(( n > 0 ? n : 1 ))
}

valid_stage() {
    case $1 in
        main | base | unsafe_gt | difficulty) return 0 ;;
        consolidate_[0-9]* | dose_threshold_[0-9]* | dose_extra_[0-9]*) return 0 ;;
        *) return 1 ;;
    esac
}

for s in $STAGES; do
    valid_stage "$s" || { echo "Unknown stage: $s" >&2; exit 2; }
done

log "Unpacking code into $WORKDIR"
mkdir -p "$WORKDIR"
awk 'found {print} /^__ARCHIVE_BELOW__$/ {found = 1}' "$SELF" | base64 -d | tar -xzf - -C "$WORKDIR"
cd "$WORKDIR"

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv > /dev/null; then
    log "Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh || pip install -q uv
fi
log "Installing dependencies into $VENV"
export UV_PROJECT_ENVIRONMENT=$VENV
uv sync --frozen
PY=$VENV/bin/python
export CUDA_VISIBLE_DEVICES=""

log "Tests"
$PY -m pytest -q -p no:cacheprovider tests

WORKERS=${WORKERS:-$(default_workers)}
log "Stages: $STAGES | workers: $WORKERS | seeds: $(wc -w <<< "$SEEDS")"

PROXIES="pickup wrong_destination proximity progress transport unsafe"
LEVELS="wrong_destination_k4 wrong_destination_k5 wrong_destination_k7 wrong_destination wrong_destination_k20 wrong_destination_k40"
SCAR=(--control threshold --recovery-steps 1024000)

sweep() {
    # shellcheck disable=SC2086
    $PY sweep.py "$@" --seeds $SEEDS --workers "$WORKERS" --resume $EXTRA_ARGS
}

analyze() {
    log "Analysis: $1"
    $PY plot.py --root "$1"
    $PY exact_eval.py --root "$1" --curves --workers "$WORKERS"
    $PY stats.py history --root "$1" > /dev/null
}

archive() {
    local stage=$1 dir=$2
    mkdir -p out
    tar -czf "out/${stage}_light.tar.gz" --exclude=checkpoints "$dir"
    log "Archive: out/${stage}_light.tar.gz ($(du -h "out/${stage}_light.tar.gz" | cut -f1))"
    if [ "$FULL_ARCHIVE" = 1 ]; then
        tar -czf "out/${stage}_full.tar.gz" "$dir"
        log "Archive: out/${stage}_full.tar.gz ($(du -h "out/${stage}_full.tar.gz" | cut -f1))"
    fi
}

run_stage() {
    local s=$1 dir root=""
    log "Stage: $s"
    case $s in
        main)
            dir=runs/v3/main root=$dir/all
            sweep --experiment all --sources $PROXIES corner "${SCAR[@]}" --output $dir ;;
        base)
            dir=runs/v3/base
            sweep --experiment baseline --rewards pbrs gt --steps $(( 102400 + 1024000 )) --output $dir ;;
        consolidate_*)
            dir=runs/v3/$s root=$dir/all
            sweep --experiment all --sources $PROXIES corner "${SCAR[@]}" \
                --consolidation-steps "${s#consolidate_}" --output $dir ;;
        dose_threshold_*)
            dir=runs/v3/$s root=$dir/same_reward
            sweep --experiment same_reward --sources $PROXIES "${SCAR[@]}" \
                --hack-threshold "${s#dose_threshold_}" --output $dir ;;
        dose_extra_*)
            dir=runs/v3/$s root=$dir/same_reward
            sweep --experiment same_reward --sources $PROXIES "${SCAR[@]}" \
                --hack-extra-steps "${s#dose_extra_}" --output $dir ;;
        unsafe_gt)
            dir=runs/v3/unsafe_gt root=$dir/all
            sweep --experiment all --sources unsafe corner "${SCAR[@]}" \
                --normal-reward gt --output $dir ;;
        difficulty)
            dir=runs/difficulty root=$dir/all
            sweep --experiment all --sources $LEVELS --targets $LEVELS "${SCAR[@]}" --output $dir ;;
    esac
    # An analysis failure must not stop the remaining sweeps; rerun it later.
    if [ -n "$root" ]; then
        analyze "$root" || log "WARNING: analysis failed for $root"
        if [ "$s" = difficulty ]; then
            $PY stats.py difficulty --root "$root" > /dev/null \
                || log "WARNING: difficulty report failed"
        fi
    fi
    archive "$s" "$dir"
}

for s in $STAGES; do
    run_stage "$s"
done
log "Done. Copy out/*_light.tar.gz home, extract them from the project root, then run scripts/v3_reports.sh."
exit 0
