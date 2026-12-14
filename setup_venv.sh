#!/bin/bash
# Create the live-mode venv (typed_lighter + cryptography).
# Dry-run needs only the system python3 + requests, no venv at all.
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
python3 -m venv "$DIR/.venv"
"$DIR/.venv/bin/pip" install --upgrade pip
"$DIR/.venv/bin/pip" install -r "$DIR/requirements.txt" typed-lighter==0.3.2 "cryptography>=42"
echo "venv ready: $DIR/.venv"
echo "dry-run: python3 $DIR/bot.py --once"
echo "live deps check: $DIR/.venv/bin/python -c \"import typed_lighter, cryptography; print('live deps ok')\""
