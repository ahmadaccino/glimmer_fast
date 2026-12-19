#!/usr/bin/env bash
# One-liner Phase 1 verification on a Vast.ai 1x RTX 4090 (sm_89):
#   MODEL_GGUF=... DFLASH_GGUF=... IDS_FILE=... ./tools/run_4090.sh
# All steps are fail-fast. Nothing here is run on macOS by the author.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_GGUF="${MODEL_GGUF:-/root/models/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf}"
DFLASH_GGUF="${DFLASH_GGUF:-/root/models/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf}"
IDS_FILE="${IDS_FILE:-/root/models/suite16.ids}"
OUT="${OUT:-bench/4090_phase1.json}"
LABEL="${LABEL:-muse-glimmer-1.5-30b-4090-phase1}"
MAX_NEW="${MAX_NEW:-256}"
MAX_SEQ="${MAX_SEQ:-32768}"
MAX_VERIFY_T="${MAX_VERIFY_T:-128}"

echo "== [1/4] build sm_89 + strict 0-spill check =="
make spills

echo "== [2/4] host unit tests (GGUF/RoPE/SAM/schedule) =="
make test

echo "== [3/4] 4090 suite benchmark =="
mkdir -p "$(dirname "$OUT")"
python3 tools/bench_4090.py suite16 \
  --bin ./glimmer_fast_iq \
  --model "$MODEL_GGUF" \
  --dflash "$DFLASH_GGUF" \
  --ids-file "$IDS_FILE" \
  --mode hybrid-both \
  --max-new "$MAX_NEW" \
  --max-seq "$MAX_SEQ" \
  --max-verify-t "$MAX_VERIFY_T" \
  --pl-boost-ctx 17 --pl-boost-avail 256 \
  --stop-ids 200001,200008 \
  --label "$LABEL" \
  --out "$OUT"

if [ -n "${REF_IDS_FILE:-}" ]; then
  echo "== [4/4] greedy token parity vs llama.cpp/llama-server reference =="
  python3 tools/parity_check.py tokens \
    --engine-stdout "${OUT}.log" \
    --ref-file "$REF_IDS_FILE" \
    --ref-tag hybrid
else
  echo "== [4/4] skipped token parity (set REF_IDS_FILE=... to compare) =="
fi

echo "DONE receipts: $OUT / ${OUT}.log"
