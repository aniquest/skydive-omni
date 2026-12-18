#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/rtc"
py="${PYTHON:-python3}"
"$py" -B create_notebook.py
"$py" -B -m unittest discover -p 'test_*.py'
