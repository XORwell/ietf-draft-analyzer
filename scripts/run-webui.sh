#!/usr/bin/env bash
# Start the IETF Draft Analyzer Web Dashboard
#
# Usage:
#   ./scripts/run-webui.sh          # Production (admin disabled)
#   ./scripts/run-webui.sh --dev    # Development (admin enabled)
cd "$(dirname "$0")/.."
python src/webui/app.py "$@"
