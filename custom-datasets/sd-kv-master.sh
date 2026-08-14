#!/bin/bash
# Build the SD-KV-MASTER dataset for 8xH200 Llama-3.3-70B (bf16 weights + fp8 KV): the decode-heavy
# counterpart to pd-kv-master. Short unique prompts, long requested answers -- the inverse of
# pd-kv-master's long-prefix / prefix-heavy shape.
#
# Three axes:
#   - TOTAL prompt length : 3 EXACT buckets, 60 / 75 / 95 tok, weighted 0.2 / 0.6 / 0.2 (mean ~76).
#                           Exact, not calibrated: the generator fits every prompt with the real
#                           tokenizer in the loop and only emits a row when the encoded length
#                           equals the bucket value. There is no chars-per-token model.
#   - intra-prompt split  : NONE. No shared prefix, no reusable document. At 60-95 tok a prompt is
#                           2-3 KV blocks total.
#   - inter-prompt mix    : 100% unique. Zero reuse, zero prefix-cache hits by construction.
#
# OSL: every prompt closes with a mandate demanding >= 650 words of continuous prose. This dataset
# does NOT set output length. run_aiperf-report.sh pins it with
#   --extra-inputs max_tokens:$OSL / min_tokens:$OSL / ignore_eos:true
# so under that runner OSL is exactly $OSL regardless of what the prompt asks for. For a run that
# honours the prompt's own length, set OSL=900 (>= 650 words) or drop those three extra-inputs.
# The 650-word mandate is an overshoot: it targets comfortably above a 500-word floor.
#
# NOT VERIFIED BY GENERATION: no request was ever issued to a model to confirm realized answer
# length. The prompts request >= 650 words; the achieved OSL under free-running sampling is unmeasured.
#
# KV pressure here is decode-side, not working-set. There is no reusable working set to place inside
# a routing band -- prefix-aware routing has nothing to route on. See SD-KV-MASTER.md section 6.
#
# Requires an interpreter with the `tokenizers` package (the fit is exact, so a tokenizer is
# mandatory, unlike gen_rag_kv_dataset.py which is stdlib-only).
#
# Regenerate byte-identically anytime (fixed seed). Override any flag.
set -euo pipefail
cd "$(dirname "$0")"

OUT="${OUT:-datasets/sd-kv-master.jsonl}"
PYTHON="${PYTHON:-/root/venv-aiperf/bin/python}"
TOKENIZER="${TOKENIZER:-/root/.cache/huggingface/hub/models--meta-llama--Llama-3.3-70B-Instruct/snapshots/6f6073b423013f6a7d4d9f39144961bfbfbc386b/tokenizer.json}"

[ -x "$PYTHON" ] || { echo "ERROR: no interpreter at $PYTHON (needs the 'tokenizers' package). Set PYTHON=..."; exit 1; }
[ -f "$TOKENIZER" ] || { echo "ERROR: tokenizer.json not found at $TOKENIZER. Set TOKENIZER=..."; exit 1; }

"$PYTHON" gen_decode_heavy_dataset.py \
  --profile sd-kv-master \
  --buckets "60:0.2,75:0.6,95:0.2" \
  --target-words 650 \
  --osl-tokens 900 \
  --n-prompts 10000 \
  --warmup-rows 200 \
  --per-replica-tokens 370000 \
  --replicas 4 \
  --block-size 32 \
  --seed 20260803 \
  --tokenizer "$TOKENIZER" \
  --out "$OUT" \
  "$@"

cat <<EOF

Built: $OUT  (+ .manifest.json, + .warmup.jsonl)
ISL: EXACT 60 / 75 / 95 tok (verified by re-encoding every row; sd within a bucket is 0).
OSL: prompts demand >= 650 words. NOT set by this dataset -- run with OSL=900, or drop the
     max_tokens/min_tokens/ignore_eos extra-inputs to let the prompt drive length.
Reuse: none. 10000 unique prompts, no shared prefixes, no prefix-cache hits by construction.
Coverage: decode-bound regime. ~977 tok/req of KV at completion (ISL+900) => ~379 concurrent
          requests fill one 370k replica, ~1515 fill the 1.48M pool.
Warmup: .warmup.jsonl holds 200 distinct prompts from the same distribution. Nothing is being made
        KV-resident -- it exists because run_aiperf-report.sh requires a warmup file, and to bring
        the server to steady state.
EOF
