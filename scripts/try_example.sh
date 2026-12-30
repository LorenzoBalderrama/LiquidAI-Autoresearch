#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f .cache/phone/mocks.py ]] || ! HF_HUB_OFFLINE=1 python -c 'from huggingface_hub import snapshot_download; snapshot_download("LiquidAI/LFM3-1.7B",local_files_only=True)' 2>/dev/null; then
  python scripts/download_model.py
fi
python -m harness.loop --config configs/phone-assistant.yaml --run-id phone-demo --tasks-per-round 8 --max-rounds 1
exec python -m serve.chat phone-demo
