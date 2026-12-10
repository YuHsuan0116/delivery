#!/usr/bin/env bash
# Build dist/runpod_v3.sh: scripts/runpod_template.sh followed by the project
# code (sources, lockfile, scripts, tests) as a base64 tarball. Rebuild after
# any code change; the result is the only file a pod needs.
set -euo pipefail
cd "$(dirname "$0")/.."

out=dist/runpod_v3.sh
mkdir -p dist
{
    sed "s/__BUILD_DATE__/$(date '+%F %T')/" scripts/runpod_template.sh
    echo "__ARCHIVE_BELOW__"
    tar -czf - --exclude=__pycache__ --exclude='*.pyc' \
        ./*.py pyproject.toml uv.lock scripts tests | base64
} > "$out"
chmod +x "$out"
echo "Built $out ($(du -h "$out" | cut -f1))"
