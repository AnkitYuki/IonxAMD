#!/bin/bash
# Build the PD-KV-MASTER dataset for 8xH200 Llama-3.3-70B (bf16 weights + fp8 KV): a long-context,
# prefix-heavy prefill/decode-disaggregation stressor with ISL deliberately spread across THREE
# buckets instead of frozen at one value. Same fleet/routing band as chat-master (the 8xH200
# reference domain), same 80/20 traffic shape -- only the prompt scale changes (~8.2k vs ~1k tok).
#
# Why three ISL buckets: a single frozen ISL lets a scheduler settle into one prefill shape. Three
# nearby-but-distinct lengths (7800 / 8200 / 8440 tok) keep chunked-prefill batching and PD transfer
# sizes varying request-to-request while the KV working set stays fixed -- that is the interesting
# regime for prefill/decode disaggregation and prefix-aware routing.
#
# Three independent axes:
#   - TOTAL prompt length : VARIED across 3 buckets, ~7800 / ~8200 / ~8440 tok, weighted
#                           0.2 / 0.6 / 0.2 (center-heavy on 8200). Realized via --shared-frac,
#                           so total = prefix / 0.8 = 1.25 x prefix.
#   - intra-prompt split  : FROZEN 80/20 (--shared-frac 0.8). Every prompt is 80% cacheable shared
#                           prefix + a 20% unique "latest user turn" tail (~1560/1640/1688 tok).
#                           Each distinct prefix keeps a CONSTANT length across reuses, so the
#                           S//32 KV blocks reuse and only the tail is recomputed.
#   - inter-prompt mix    : 80% reuse / 20% one-shot, Zipf(1.1) popularity, min 3 reuses.
#                           One-shot cold-miss traffic renders at the middle bucket (~8200 tok).
#
# Bucket -> prefix mapping (prefix must be a whole 32-token KV block):
#   ISL 7800 -> prefix 6240 (32x195)   exact
#   ISL 8200 -> prefix 6560 (32x205)   exact  <- dominant bucket
#   ISL 8450 -> prefix 6752 (32x211)   lands at ISL 8440; 8450 has no 32-aligned solution at an
#                                      exact 80/20 split (0.8x8450 = 6760, not a block multiple).
#                                      Holding the split at exactly 80/20 was the priority.
#
# Working set WS ~1.19M tok over ~182 distinct prefixes, in-band for the same routing domains as
# chat-master (TP2xDP4 / TP2xDP2 / TP1xDP8 / TP1xDP4; TP1xDP4's 1.48M pool is the binding ceiling).
# NOTE: long prefixes mean far fewer routing keys than chat-master (~182 vs 1329) at the same WS.
#
# ISL is calibrated against the REAL Llama-3.3 tokenizer at this exact config (aiperf counts input
# tokens client-side with add_special_tokens=False and NO chat template, so the number on CogniScore
# == the tokenized prompt text). MEASURED over the full 10k with meta-llama/Llama-3.3-70B-Instruct:
#   bucket 7800 -> mean 7802.8  median 7803  (range 7735-7875)   13.9% of requests
#   bucket 8200 -> mean 8194.5  median 8194  (range 8087-8297)   56.2% of requests
#   bucket 8440 -> mean 8426.2  median 8424  (range 8357-8522)   29.9% of requests
#   overall     -> mean 8209.4  median 8203
# The +-70 tok spread inside each bucket is real-tokenizer variance across doc content (the prefix
# TOKEN length is constant per prefix, so KV reuse is unaffected). --chars-per-token 6.1136 IS the
# calibration: it equals the measured chars/token of this synthetic English, so realized ISL lands
# on 1.25 x bucket. Re-calibrate (measure chars/token, set it) if you change buckets / seed / WS.
#
# Request-share note: --buckets weights apply to DISTINCT-PREFIX COUNT, not request count. Realized
# request shares (13.9/56.2/29.9) drift from 20/60/20 for two reasons: the 2000 one-shots all render
# at the middle bucket, and Zipf(1.1) over only 182 prefixes is head-heavy -- the single hottest
# prefix takes 1608/10000 requests (16%) and it happens to sit in the 8440 bucket. Lower --zipf-s
# for request shares closer to the bucket weights.
#
# Regenerate byte-identically anytime (fixed seed). Override any flag.
set -euo pipefail
cd "$(dirname "$0")"

OUT="${OUT:-datasets/pd-kv-master.jsonl}"

python3 gen_rag_kv_dataset.py \
  --profile pd-kv-master \
  --per-replica-tokens 370000 \
  --replicas 4 \
  --target-ws-tokens 1190000 \
  --buckets "6240:0.2,6560:0.6,6752:0.2" \
  --shared-frac 0.8 \
  --chars-per-token 6.1136 \
  --block-size 32 \
  --n-prompts 10000 \
  --unique-frac 0.2 \
  --min-repeats 3 \
  --dist zipf --zipf-s 1.1 \
  --seed 20260803 \
  --out "$OUT" \
  "$@"

cat <<EOF

Built: $OUT  (+ .manifest.json, + .warmup.jsonl)
ISL: three buckets, real-tokenizer means 7803 / 8195 / 8426 tok (buckets weighted 0.2/0.6/0.2 by
     distinct-prefix count => realized request shares 13.9% / 56.2% / 29.9%; overall mean 8209).
Intra-prompt: frozen 80/20 shared-prefix/unique-tail. Inter-prompt: 80% reuse / 20% one-shot.
Clustering verified against the real gateway fingerprint: 2182 distinct keys (182 reusable +
2000 one-shot), 182 keys carry 8000/10000 requests. Warm with the .warmup.jsonl first.
Coverage: same 8xH200 routing band as chat-master -- TP2xDP4 / TP2xDP2 / TP1xDP8 / TP1xDP4.
Validate num_gpu_blocks on TP1xDP4 (tight ceiling 1.48M) and TP2 (floor 960k) before timing.
Note: at ISL ~8.2k a single replica holds only ~56 full prefixes (370k/6560) -- keep concurrency
      below that if you want the reuse to be KV-resident rather than evicted between turns.
EOF
