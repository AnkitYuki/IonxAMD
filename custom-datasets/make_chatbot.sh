#!/bin/bash
# Build the CHATBOT / multi-turn-chat dataset for the ACTUAL fleet:
#   8xH100 80GB, Llama-3.3-70B bf16 + fp8 KV, 2x vLLM instances each TP=4/DP=1, behind haproxy
#   (leastconn) on :8000. Many SHORT shared prefixes (conversation history / FAQ context) + a real
#   unique tail (latest user turn). Regenerate byte-identically anytime (fixed seed). Override any flag.
#
# Chatbot shape vs RAG:
#   - many short prefixes (768-1536 tok) instead of few long RAG docs -> more routing decisions.
#   - intra-prompt split 70/30 (shared/unique) instead of ~97/99 -> realistic physical block reuse
#     (S//32 blocks reused, the ~30% tail recomputed every turn).
set -euo pipefail
cd "$(dirname "$0")"

OUT="${OUT:-datasets/chatbot-sweet-8xh100-2xtp4.jsonl}"

# MEASURED fleet KV budget (validate against YOUR deployment before a real run):
#   vllm:cache_config_info -> num_gpu_blocks=30023, block_size=32  =>  ~960k tok/instance
#   2 vLLM instances (TP4 each) => 2 replicas => ~1.92M-token pool.
#   Sweet spot = between 960k (floor) and 1.92M (pool). ws-multiplier 1.3 => ~1.25M (0.65x pool),
#   chosen low in-band for max headroom below the pool ceiling (least eviction / OOM pressure).
python3 gen_rag_kv_dataset.py \
  --profile chatbot \
  --per-replica-tokens 960000 \
  --replicas 2 \
  --block-size 32 \
  --ws-multiplier 1.3 \
  --chars-per-token 5.9 \
  --buckets "768:0.3,1024:0.4,1536:0.3" \
  --shared-frac 0.7 \
  --n-prompts 20000 \
  --unique-frac 0.2 \
  --min-repeats 3 \
  --dist zipf --zipf-s 1.1 \
  --seed 20260718 \
  --out "$OUT" \
  "$@"

cat <<EOF

Built: $OUT  (+ .manifest.json, + .warmup.jsonl)
Note: the runner (aiperf-cw/run_aiperf-report.sh) defaults to chat-master, NOT this file. To use
this 8xH100 reference instead:
  CUSTOM_DATASET=$(pwd)/$OUT ./run_aiperf-report.sh   # warmup auto-derives ${OUT##*/}.warmup path
EOF
