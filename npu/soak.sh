#!/bin/bash
# Serialize all suites. Stop the entire run on thermal or RPC failure.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${GHOSTDRAKE_HOME:-$HOME/local-ai/neutrino-x2}/validation-$(date +%Y%m%d-%H%M%S)"
mkdir -m 700 "$out"
echo "$out"
git rev-parse HEAD > "$out/revision"
./htp long > "$out/long.jsonl"
./htp sweep prefill > "$out/prefill.jsonl"
./htp sweep depths > "$out/depths.jsonl"
