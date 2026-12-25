#!/bin/bash
set -eu
cd "$(dirname "$0")"
root=${GHOSTDRAKE_HOME:-$HOME/local-ai/neutrino-x2}
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE
run_eval(){
  uclampset -m 0 -M 340 taskset -c 6-11 "$root/venv/bin/python" -u "$@"
}
run_eval check_context.py >"$root/reference-context.jsonl"
run_eval quality.py "$@" >"${QUALITY_OUTPUT:-$root/quality.jsonl}"
