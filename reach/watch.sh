#!/usr/bin/env bash
set -euo pipefail
# Run from the project root.
if [[ -x .venv/bin/python ]]; then
    exec .venv/bin/python -m reach.watch "$@"
fi
if ! python3 -c 'import numpy, pybullet' >/dev/null 2>&1; then
    export PYTHONPATH="/var/tmp/panda-reaching-py310${PYTHONPATH:+:$PYTHONPATH}"
fi
export OPENBLAS_NUM_THREADS=1
exec python3 -m reach.watch "$@"

