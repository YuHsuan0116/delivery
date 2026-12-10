#!/usr/bin/env bash
# Package the SCAR results for sharing, as two archives in runs/exports/:
#   scar_data_<stamp>.tar.gz     every analysis output and raw training log under
#                                runs/, plus a snapshot of the code
#   scar_data_<stamp>_models.tar the final model.zip of every run (MODELS=0: skip)
# Checkpoints (~30 GB) are never packed. Both archives extract into one
# scar_data_<stamp>/ directory.
#
#   bash scripts/pack_data.sh
#   SKIP="runs/v3/unsafe_gt" bash scripts/pack_data.sh   # leave out a stage still running
set -euo pipefail
cd "$(dirname "$0")/.."

STAMP=${STAMP:-$(date +%Y%m%d_%H%M)}
OUT=${OUT:-runs/exports}
SKIP=${SKIP:-}
MODELS=${MODELS:-1}
NAME=scar_data_$STAMP

mkdir -p "$OUT"
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT

# Code snapshot, so the numbers can be traced to what produced them.
mkdir -p "$stage/code"
cp ./*.py pyproject.toml uv.lock "$stage/code/"
cp -r scripts tests "$stage/code/"
find "$stage/code" -name __pycache__ -prune -exec rm -rf {} +

excludes=(--exclude=checkpoints --exclude=model.zip --exclude='*.partial.zip'
          --exclude=__pycache__ --exclude="$OUT")
for s in $SKIP; do excludes+=(--exclude="$s"); done

# Status of each sweep at packing time: runs finished out of runs started.
status() {
    local d=$1 started finished
    if [[ " $SKIP " == *" $d "* ]]; then echo "not included (still running)"; return; fi
    started=$(find "$d" -name config.json -not -path '*/checkpoints/*' | wc -l)
    # A finished run has summary.json (v1 runs predate it: model.zip).
    finished=$(find "$d" -name config.json -not -path '*/checkpoints/*' -printf '%h\n' \
        | while read -r r; do [ -f "$r/summary.json" ] || [ -f "$r/model.zip" ] && echo; done | wc -l)
    if [ "$started" -eq "$finished" ]; then echo "complete, $finished runs"
    else echo "incomplete: $finished of $started started runs finished"; fi
}
{
    echo "# SCAR data, packed $(date '+%F %T')"
    echo
    echo "Hack a proxy reward, recover with PBRS, then rehack: is rehacking faster afterwards?"
    echo "Every sweep directory holds sweep_config.json, oracle_returns.json, histories.json,"
    echo "pairs.json, one directory per training run (config.json, eval.csv, summary.json,"
    echo "monitor CSVs, log) and analysis/ (reports *.md, CSV tables, figures)."
    echo
    echo "The final model.zip of every run is in the separate ${NAME}_models.tar, which"
    echo "extracts into the same directory; plot.py and stats.py need it to rerun"
    echo "(run from code/ with runs/ beside it). Checkpoints (about 30 GB) are left out,"
    echo "so exact_eval.py cannot be rerun; its outputs (analysis/exact_*.csv) are here."
    echo
    echo "| directory | status at packing time |"
    echo "|---|---|"
    for d in runs/v3/* runs/difficulty runs/difficulty_pilot runs/scar_v2 runs/scar_v2_pilot runs/scar_v1 runs/sweep_64_64_64; do
        [ -d "$d" ] && echo "| $d | $(status "$d") |"
    done
} > "$stage/README.md"

archive=$OUT/$NAME.tar.gz
# Exit status 1 = a file changed while being read (a log still being written).
tar -czf "$archive" "${excludes[@]}" \
    --transform "s,^,$NAME/," -C "$stage" README.md code -C "$PWD" runs \
    || [ $? -eq 1 ]
echo "Built $archive ($(du -h "$archive" | cut -f1))"

if [ "$MODELS" = 1 ]; then
    models=$OUT/${NAME}_models.tar
    skip=(-not -path '*/checkpoints/*' -not -path "$OUT/*")
    for s in $SKIP; do skip+=(-not -path "$s/*"); done
    # Already compressed (zip), so a plain tar.
    find runs -name model.zip "${skip[@]}" -print0 \
        | tar -cf "$models" --null -T - --transform "s,^,$NAME/,"
    echo "Built $models ($(du -h "$models" | cut -f1))"
fi
