#!/bin/bash
# Only resume a pilot collected with matching native projection semantics.
set -eu
cd "$(dirname "$0")"
root=${GHOSTDRAKE_HOME:-$HOME/local-ai/neutrino-x2}
while systemctl --user is-active --quiet ghostdrake-quality; do sleep 15; done
resume=()
if [[ -f "$root/quality.jsonl" ]] && grep -q '"suite": "ifeval", "evaluated":' "$root/quality.jsonl" && grep -q '"engine": "rotated-eora-v1"' "$root/quality.jsonl"; then
  resume=(--resume "$root/quality.jsonl")
fi
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE
exec uclampset -m 0 -M 340 taskset -c 6-11 "$root/venv/bin/python" -u quality.py --limit 2000 --tokens 160 "${resume[@]}" > "$root/full-quality.jsonl"
