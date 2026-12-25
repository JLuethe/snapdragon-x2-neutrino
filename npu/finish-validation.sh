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
./htp kv-check > "$out/kv.jsonl"
./htp profile > "$out/profile.jsonl"
./htp overlap-check > "$out/overlap.jsonl"
./htp pages-check > "$out/pages.jsonl"
./htp hot-check > "$out/hot.jsonl"
./htp verify > "$out/verify.jsonl"
./htp concurrent > "$out/concurrent.jsonl"
if [[ -f npu/build/queue/host.so && -f npu/build/queue/libghosthtp_skel.so ]]; then
  ./htp queue-check > "$out/queue.jsonl"
fi
