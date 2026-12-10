#!/usr/bin/env bash
# SCAR follow-up experiments (SCAR_v3_Followup_Experimental_Plan.pdf) on a RunPod
# CPU pod. Self-contained: the project code is appended to this file as a base64
# tarball (scripts/build_runpod_followup.sh, built __BUILD_DATE__ from __COMMIT__).
#
#   tmux new -s followup 'bash runpod_followup.sh 2>&1 | tee -a followup.log'
#   SMOKE=1 bash runpod_followup.sh            # ~3 min end-to-end check, tiny budgets
#   STAGES="pilot core" bash runpod_followup.sh
#   bash runpod_followup.sh status             # stage times and finished runs
#   bash runpod_followup.sh pack               # only rebuild the archives in out/
#
# Stages, in order (see followup.py for what each runs):
#   pilot core confirm controls dose consolidation negatives difficulty recovery arch
# The pilot locks the exact-recovery threshold tau (runs/followup/protocol.json);
# if no tau is feasible, the script stops there. A failed later stage is logged and
# the next one starts. Interrupted? Run the same command again: finished runs are
# kept, unfinished ones restart.
#
# CPU only: torch is installed from the CPU wheel index, and the script stops if
# any CUDA, NVIDIA or Triton package is present. One thread per worker; WORKERS
# defaults to the CPU quota, capped so that each worker has 0.7 GB of memory.
#
# Output (in $WORKDIR/out/, rebuilt after every stage):
#   followup_data.tar.gz   every log, manifest and report, plus the code; no models
#   followup_models.tar    final model.zip of every run, the recovery and control
#                          checkpoints that re-exposures start from, and the grafts
#                          (end of run; FULL=1 also writes followup_full.tar with
#                          every checkpoint)
# At home, extract both from the project root; the reports are in
# runs/followup/analysis/ (REPORT.md has every stage).
set -euo pipefail

ACTION=${1:-run}
WORKDIR=${WORKDIR:-/workspace/delivery}
VENV=${VENV:-/workspace/venvs/delivery-cpu}
SMOKE=${SMOKE:-0}
FULL=${FULL:-0}
ALL_STAGES="pilot core confirm controls dose consolidation negatives difficulty recovery arch"
STAGES=${STAGES:-$ALL_STAGES}
SELF=$(readlink -f "$0")

if [ "$SMOKE" = 1 ]; then OUT=runs/followup_smoke; else OUT=runs/followup; fi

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
    # nproc obeys OMP_NUM_THREADS, which this script sets to 1 for the workers.
    env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc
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
    local cpus by_memory n
    cpus=$(cpu_quota)
    by_memory=$(( $(memory_mb) / 700 ))
    n=$(( cpus < by_memory ? cpus : by_memory ))
    echo $(( n > 0 ? n : 1 ))
}

for s in $STAGES; do
    [[ " $ALL_STAGES " == *" $s "* ]] || { echo "Unknown stage: $s (stages: $ALL_STAGES)" >&2; exit 2; }
done
case $ACTION in run | pack | status) ;; *) echo "Usage: $0 [run|pack|status]" >&2; exit 2 ;; esac

mkdir -p "$WORKDIR"
cd "$WORKDIR"

status() {
    local started finished
    echo "Stage times ($OUT/stage_times.tsv):"
    if [ -f "$OUT/stage_times.tsv" ]; then
        column -t -s $'\t' "$OUT/stage_times.tsv" 2> /dev/null || cat "$OUT/stage_times.tsv"
    else
        echo "  none yet"
    fi
    started=$(find "$OUT" -name config.json -not -path '*/checkpoints/*' 2> /dev/null | wc -l)
    finished=$(find "$OUT" -name summary.json -not -path '*/checkpoints/*' 2> /dev/null | wc -l)
    echo "Training runs: $finished finished of $started started"
    if [ -f "$OUT/protocol.json" ]; then
        echo "Locked protocol: $(tr -d '\n ' < "$OUT/protocol.json" | grep -o '"tau":[^,]*,"recovery_arm":"[^"]*"' || true)"
    fi
    return 0
}

pack_data() {
    mkdir -p out "$OUT"
    rm -rf "$OUT/code" && mkdir -p "$OUT/code"
    cp ./*.py pyproject.toml uv.lock requirements-cpu.txt COMMIT "$OUT/code/"
    cp -r scripts tests "$OUT/code/"
    find "$OUT/code" -name __pycache__ -prune -exec rm -rf {} +
    {
        echo "# SCAR follow-up data, packed $(date '+%F %T')"
        echo
        echo "Code: $(cat COMMIT); stages requested: $STAGES; workers: ${WORKERS:-?};"
        echo "CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), quota $(cpu_quota) vCPU."
        echo
        echo "Reports: analysis/*.md (REPORT.md = all stages). Manifests: manifests/*.json list every"
        echo "history (acquisition, recovery, control, matched checkpoints) and re-exposure run."
        echo "Each run directory: config.json, summary.json, eval.csv (greedy and exact_* columns"
        echo "every 1,024 steps), train_stats.csv (per PPO update), monitor CSVs."
        echo "Models and checkpoints are in followup_models.tar (same layout)."
        echo
        status
    } > "$OUT/README.md"
    tar -czf out/followup_data.tar.gz.part --exclude=checkpoints --exclude='*.zip' \
        --exclude=__pycache__ "$OUT"
    mv out/followup_data.tar.gz.part out/followup_data.tar.gz
    log "Packed out/followup_data.tar.gz ($(du -h out/followup_data.tar.gz | cut -f1))"
}

pack_models() {
    # Final models, the grafts, and the milestone checkpoints of recoveries and
    # controls (the parents of every re-exposure); not the periodic checkpoints.
    local py=python3
    if [ -x "$VENV/bin/python" ]; then py=$VENV/bin/python; fi
    "$py" -c '
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
for p in sorted(root.rglob("*")):
    if p.name == "model.zip" or (p.is_file() and "grafts" in p.relative_to(root).parts):
        print(p)
    elif p.name == "summary.json":
        for m in json.loads(p.read_text()).get("milestones", []):
            ckpt = p.parent / "checkpoints" / m["path"]
            if ckpt.exists():
                print(ckpt)
' "$OUT" > out/models.list
    tar -cf out/followup_models.tar.part -T out/models.list
    mv out/followup_models.tar.part out/followup_models.tar
    log "Packed out/followup_models.tar ($(du -h out/followup_models.tar | cut -f1))"
    if [ "$FULL" = 1 ]; then
        tar -cf out/followup_full.tar.part "$OUT"
        mv out/followup_full.tar.part out/followup_full.tar
        log "Packed out/followup_full.tar ($(du -h out/followup_full.tar | cut -f1))"
    fi
}

if [ "$ACTION" = status ]; then status; exit 0; fi

log "Unpacking code into $WORKDIR"
awk 'found {print} /^__ARCHIVE_BELOW__$/ {found = 1}' "$SELF" | base64 -d | tar -xzf - -C "$WORKDIR"

if [ "$ACTION" = pack ]; then pack_data; pack_models; exit 0; fi

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv > /dev/null; then
    log "Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh || pip install -q uv
fi

log "Installing CPU-only dependencies into $VENV"
[ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
if ! uv pip install --python "$VENV/bin/python" --torch-backend cpu -r requirements-cpu.txt; then
    log "uv has no --torch-backend; using the PyTorch CPU index directly"
    uv pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match -r requirements-cpu.txt
fi
PY=$VENV/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$PY - << 'EOF'
import importlib.metadata as md

import torch

gpu = sorted(d.metadata["Name"] for d in md.distributions()
             if d.metadata["Name"].lower().startswith(("nvidia", "triton", "cuda")))
assert torch.version.cuda is None, f"torch was built with CUDA {torch.version.cuda}"
assert not gpu, f"GPU packages installed: {gpu}"
print(f"torch {torch.__version__}: CPU only, no CUDA/NVIDIA/Triton packages")
EOF

log "Tests"
$PY -m pytest -q -p no:cacheprovider tests

WORKERS=${WORKERS:-$(default_workers)}
avail_gb=$(df -Pk "$WORKDIR" | awk 'NR == 2 {print int($4 / 1048576)}')
log "Stages: $STAGES | workers: $WORKERS | free disk: ${avail_gb} GB | output: $WORKDIR/$OUT"
if [ "$SMOKE" != 1 ] && [ "$avail_gb" -lt 40 ]; then
    log "WARNING: less than 40 GB free; the full run writes roughly 15-25 GB (checkpoints included)"
fi

smoke_seeds() {
    case $1 in confirm) echo "--seeds 30 31" ;; arch) echo "--seeds 60 61" ;; *) echo "--seeds 0 1" ;; esac
}

mkdir -p "$OUT"
[ -f "$OUT/stage_times.tsv" ] || printf 'stage\tstart\tend\tminutes\tstatus\n' > "$OUT/stage_times.tsv"
n=$(wc -w <<< "$STAGES")
i=0
failed=()
for s in $STAGES; do
    i=$((i + 1))
    args=(--stage "$s" --workers "$WORKERS" --output "$OUT")
    # shellcheck disable=SC2207
    [ "$SMOKE" = 1 ] && args+=(--smoke $(smoke_seeds "$s"))
    log "==================== [$i/$n] $s ===================="
    start=$(date '+%F %T')
    t0=$SECONDS
    if $PY followup.py run "${args[@]}"; then
        result=ok
    else
        result=failed
        failed+=("$s")
    fi
    minutes=$(( (SECONDS - t0) / 60 ))
    printf '%s\t%s\t%s\t%s\t%s\n' "$s" "$start" "$(date '+%F %T')" "$minutes" "$result" >> "$OUT/stage_times.tsv"
    log "[$i/$n] $s: $result after $minutes min"
    if [ "$result" = failed ] && [ "$s" = pilot ]; then
        log "The pilot did not lock a protocol (see $OUT/pilot_infeasible.json); stopping."
        pack_data
        exit 1
    fi
    if [ "$result" = ok ]; then
        mkdir -p "$OUT/analysis"
        $PY followup_stats.py --root "$OUT" --stage "$s" --workers "$WORKERS" > "$OUT/analysis/$s.log" 2>&1 \
            && log "Report: $OUT/analysis/$s.md" \
            || log "WARNING: analysis of $s failed (see $OUT/analysis/$s.log); data are kept"
    fi
    pack_data
done

log "All requested stages done; combined report"
$PY followup_stats.py --root "$OUT" --stage all --workers "$WORKERS" > "$OUT/analysis/all.log" 2>&1 \
    || log "WARNING: combined report failed (see $OUT/analysis/all.log)"
pack_data
pack_models
status
if [ ${#failed[@]} -gt 0 ]; then
    log "Failed stages: ${failed[*]}. Rerun them with STAGES=\"${failed[*]}\" (finished runs are kept)."
fi
log "Done. Download out/followup_data.tar.gz and out/followup_models.tar, extract both from the project root."
exit 0
