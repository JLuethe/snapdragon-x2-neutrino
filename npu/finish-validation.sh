#!/bin/bash
# Serial follow-up for an existing validation run. Never proceed after an
# interrupted or failed soak, or while its HTP session could be in use.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?validation output folder required}
while systemctl --user is-active --quiet ghostdrake-validation.service; do
  sleep 30
done
[[ $(wc -l < "$out/depths.jsonl") == 72 ]]
git rev-parse HEAD > "$out/followup-revision"
root=${GHOSTDRAKE_HOME:-$HOME/local-ai/neutrino-x2}
py="$root/venv/bin/python"
export OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=ARMV8
./htp kv-check > "$out/kv.jsonl"
./htp profile > "$out/profile.jsonl"
./htp tune > "$out/tune.jsonl"
if [[ ${GHOSTDRAKE_EXTENDED:-0} == 1 ]]; then
  ./htp tune --wide > "$out/wide.jsonl"
  "$py" npu/analysis_report.py profile "$out/profile.jsonl" > "$out/breakdown.json"
  if [[ -s "$root/visit-v1/0.npz" ]]; then
    cases=()
    for i in 0 8 20 40 60; do
      if [[ -s "$root/visit-v1/$i.npz" ]]; then cases+=("$i"); fi
    done
    "$py" visit_probe.py device "${cases[@]}" > "$out/visits.jsonl"
  fi
  if [[ -s "$root/parity-eora/099.npz" ]]; then
    "$py" parity.py device > "$out/parity.jsonl"
    "$py" npu/analysis_report.py routes "$out/parity.jsonl" > "$out/experts.json"
  fi
  ./htp long --limit 8192 --kv balanced > "$out/corrected.jsonl"
fi
./htp retrieval-check > "$out/controls.jsonl"
./htp overlap-check > "$out/overlap.jsonl"
./htp pages-check > "$out/pages.jsonl"
./htp hot-check > "$out/hot.jsonl"
./htp verify > "$out/verify.jsonl"
if [[ -x npu/build/ghostd ]]; then
  "${GHOSTDRAKE_HOME:-$HOME/local-ai/neutrino-x2}/venv/bin/python" server_check.py --htp > "$out/native-server.jsonl"
fi
./htp concurrent > "$out/concurrent.jsonl"
if [[ -f npu/build/queue/host.so && -f npu/build/queue/libghosthtp_skel.so ]]; then
  ./htp queue-check > "$out/queue.jsonl"
fi
if [[ ${GHOSTDRAKE_EXTENDED:-0} == 1 ]]; then
  ./htp long --limit 131072 --kv int4 > "$out/extended.jsonl"
fi
