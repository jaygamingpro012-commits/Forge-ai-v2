#!/usr/bin/env bash
# Pod entry point. The launcher (backend/forge/launch.py) checks the GPU, picks the
# model from FORGE_PROFILE, starts vLLM in the background (log: model log in the UI)
# and serves the platform on port 7860. Stopping the pod stops both.
set -euo pipefail
cd /app/backend
exec python3 -m forge
