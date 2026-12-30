#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python -m harness.loop --config tools.yaml "$@"
