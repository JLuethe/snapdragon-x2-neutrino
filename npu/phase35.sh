#!/bin/bash
# One hardware session at a time. A transport diagnostic must not cancel
# independent direct-FastRPC runs. Keep each experiment's log independently.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${GHOSTDRAKE_HOME:-$HOME/local-ai/neutrino-x2}
out=${1:?fresh output directory required}
mkdir "$out"
py="$root/venv/bin/python"
export OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=ARMV8
exec 9>"$root/phase35.lock"
flock -n 9
run() {
  local name=$1 rc=0
  shift
  "$@" > "$out/$name.jsonl" 2>"$out/$name.err" || rc=$?
  printf '%s %s %s\n' "$(date -Is)" "$name" "$rc" >> "$out/status"
  if grep -q 'NPU thermal stop' "$out/$name.err"; then exit 1; fi
}
git rev-parse HEAD > "$out/revision"
sha256sum npu/build/{,lab/}libghosthtp_skel.so > "$out/builds"
run transport ./htp queue-check
run cache "$py" npu/cache_trial.py
# Test previously wrong cases first, then all remaining prompts exactly once.
if [[ -n ${PARITY_BASELINE:-} ]]; then
  readarray -t order < <("$py" - "$PARITY_BASELINE" <<'PY'
import json,sys
rows=list(map(json.loads,open(sys.argv[1])))
assert sorted(x['case'] for x in rows)==list(range(100))
for row in sorted(rows,key=lambda x:x["npu_python"]["top1_match"]):
    print(row["case"])
PY
)
  [[ ${#order[@]} == 100 ]]
else
  mapfile -t order < <(seq 0 99)
fi
run parity "$py" npu_trials.py 3 "${order[@]}"
run verification env GHOSTDRAKE_LAB=1 "$py" npu/verify_v81.py
run sustained env GHOSTDRAKE_LAB=1 "$py" npu/sustained.py --tokens 64
run archive ./htp long --limit 8192 --kv balanced --probe archive
run garden ./htp long --limit 131072 --kv int4 --probe garden
