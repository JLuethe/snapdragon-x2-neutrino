#!/bin/bash
# Run the reasoning comparison on the same three cores after trace capture.
set -euo pipefail
cd "$(dirname "$0")"
root=${GHOSTDRAKE_HOME:-$HOME/local-ai/neutrino-x2}
while systemctl --user is-active --quiet ghostdrake-parity || systemctl --user is-active --quiet ghostdrake-visits; do
  sleep 20
done
export OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=ARMV8 OMP_WAIT_POLICY=PASSIVE
exec uclampset -m 0 -M 260 taskset -c 2-4 "$root/venv/bin/python" -u quality_probe.py --limit 10 > "$root/reasoning.jsonl"
