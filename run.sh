#!/usr/bin/env bash
# One-command run on macOS/Linux. Pass options through, e.g.:  ./run.sh --mode full
cd "$(dirname "$0")"
exec python3 run_all.py "$@"
