#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .node-venv
.node-venv/bin/python -m pip install --only-binary=:all: -r requirements-node.txt
printf '%s\n' 'Installed locally. No service started. Read research/LUM-007.md before use.'
