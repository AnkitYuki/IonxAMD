#!/bin/bash
# Build the CHAT-MASTER dataset for 8xH200 Llama-3.3-70B (bf16 weights + fp8 KV): a customer-support
# chat mimic that reports ISL ~= 1000 tok/req -- an apples-to-apples match to the synthetic ISL=1000
# baseline (aiperf counts input tokens client-side with add_special_tokens=False and NO chat template,
# so the number on CogniScore == the tokenized prompt text; calibrated with the real Llama-3.3 tokenizer
# AT THIS EXACT CONFIG -- mean 999.6 / median 1000 over the full 20k at --target-prompt-tokens 1007.
# NOTE: the mean is occurrence-weighted (Zipf), so re-calibrate T if you change buckets / seed / WS.
#
# Sweet-spot working set WS ~1.19M (in-band across TP2xDP4 / TP2xDP2 / TP1xDP8 / TP1xDP4).
# Three independent axes:
#   - TOTAL prompt length : FROZEN ~1000 tok  (--target-prompt-tokens 1007 -> real ISL ~1000).
#   - intra-prompt split  : VARIED to mimic real support (short latest-customer-message over a large,
#                           cacheable system+KB+history prefix). Shared prefixes 800/896/960 tok over
#                           a ~1007-tok prompt => splits ~79% / 89% / 95%; latest-message tails
#                           ~207 / 111 / 47 tok (detailed opening / typical turn / short follow-up),
#                           weighted 0.25/0.35/0.40 toward the short follow-ups that dominate support.
#                           Each distinct prefix keeps a CONSTANT length across reuses (KV reuse
#                           preserved); the split varies BETWEEN prefixes.
#   - inter-prompt mix    : 80% reuse / 20% one-shot, Zipf(1.1) popularity, min 3 reuses.
#
# Regenerate byte-identically anytime (fixed seed). Override any flag.
set -euo pipefail
cd "$(dirname "$0")"

OUT="${OUT:-datasets/chat-master-8xh200.jsonl}"

python3 gen_rag_kv_dataset.py \
  --profile chat-master \
  --target-ws-tokens 1190000 \
  --buckets "800:0.25,896:0.35,960:0.40" \
  --target-prompt-tokens 1007 \
  --chars-per-token 5.9 \
  --block-size 32 \
  --n-prompts 20000 \
  --unique-frac 0.2 \
  --min-repeats 3 \
  --dist zipf --zipf-s 1.1 \
  --seed 20260720 \
  --per-replica-tokens 370000 \
  --replicas 4 \
  --out "$OUT" \
  "$@"

cat <<EOF

Built: $OUT  (+ .manifest.json, + .warmup.jsonl)
ISL: total prompt frozen ~= 1000 tok/req (calibrated real tokenizer -> mean ~1000, median 1000),
     matching synthetic ISL=1000 on CogniScore. Support-realistic splits ~79/89/95% (tails ~212/116/52).
Coverage: CIP routing for TP2xDP4 / TP2xDP2 / TP1xDP8 / TP1xDP4 (Endpoints>=2, in-band) +
          vLLM-baseline/internal-APC reference for single-endpoint 8-GPU deployments.
Validate num_gpu_blocks on TP1xDP4 (tight ceiling 1.48M) and TP2 (floor 960k) before timing.
EOF
