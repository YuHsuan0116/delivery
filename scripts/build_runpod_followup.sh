#!/usr/bin/env bash
# Build dist/runpod_followup.sh: scripts/runpod_followup_template.sh followed by
# the project code as a base64 tarball, with requirements-cpu.txt (uv.lock
# without the CUDA/NVIDIA/Triton packages; the pod installs torch from the CPU
# index) and COMMIT. Rebuild after any code change; the result is the only file
# a pod needs.
set -euo pipefail
cd "$(dirname "$0")/.."

out=dist/runpod_followup.sh
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
UV=$(command -v uv || echo "$HOME/.local/bin/uv")

"$UV" export --frozen --no-hashes --no-emit-project --format requirements-txt \
    | grep -vE '^\s*(#|$)' | grep -viE '^(nvidia-|triton|cuda-)' > "$tmp/requirements-cpu.txt"
grep -q '^torch==' "$tmp/requirements-cpu.txt" || { echo "torch missing from the export" >&2; exit 1; }

commit=$(git rev-parse --short HEAD 2> /dev/null || echo unknown)
[ -z "$(git status --porcelain 2> /dev/null)" ] || commit="$commit+uncommitted"
echo "$commit (built $(date '+%F %T'))" > "$tmp/COMMIT"

mkdir -p dist
{
    sed -e "s/__BUILD_DATE__/$(date '+%F %T')/" -e "s/__COMMIT__/$commit/" scripts/runpod_followup_template.sh
    echo "__ARCHIVE_BELOW__"
    tar -czf - --exclude=__pycache__ --exclude='*.pyc' \
        ./*.py pyproject.toml uv.lock scripts tests -C "$tmp" requirements-cpu.txt COMMIT | base64
} > "$out"
chmod +x "$out"
echo "Built $out ($(du -h "$out" | cut -f1)), code $commit"
