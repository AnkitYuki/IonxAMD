# `sd-kv-master` — dataset specification

Decode-heavy load-test dataset for **8×H200 / Llama-3.3-70B (bf16 weights + fp8 KV)**. Short unique
prompts at exactly 60 / 75 / 95 tokens, each demanding a ≥650-word answer. The inverse shape of
[`pd-kv-master`](./PD-KV-MASTER.md): no shared prefixes, no reusable working set, KV pressure entirely
decode-side.

| | |
|---|---|
| Builder | `sd-kv-master.sh` |
| Generator | `gen_decode_heavy_dataset.py` (new; `gen_rag_kv_dataset.py` cannot emit prompts this short) |
| Seed | `20260803` (byte-identical on every rebuild) |
| Built | 2026-08-04 |
| Build time | 12.5 s (118,482 tokenizer encode calls) |
| Target fleet | 8×H200, Llama-3.3-70B, bf16 weights, fp8 KV, block size 32 |
| ISL | **exact** 60 / 75 / 95 tok — fitted by encoding, not calibrated |
| OSL | requested in-prompt (≥650 words); **not set by this dataset** — see §11 |

> **Why a new generator.** `gen_rag_kv_dataset.py` enforces `FINGERPRINT_CHARS + FINGERPRINT_MARGIN_CHARS`
> = 2,560 chars minimum per prompt so the gateway's leading-2,048-char fingerprint falls entirely
> inside the shared document. A 60–95-token prompt is 280–526 chars and trips that guard by
> construction, so this dataset uses a separate generator.

---

## 1. Output files

| File | Rows | Bytes | On disk | SHA-256 |
|---|---|---|---|---|
| `datasets/sd-kv-master.jsonl` | 10,000 | 4,060,906 | 3.9 MB | `95466df476c40c26086c6c643c2b94fcec444e8befca493852b3dacff7b1c2cf` |
| `datasets/sd-kv-master.warmup.jsonl` | 200 | 82,081 | 80 KB | `bbfc345b78d6882da690bdc4625a897e4050c8d39b5bb483f6dcc80e538b49da` |
| `datasets/sd-kv-master.manifest.json` | — | 2,058 | 2.0 KB | `bb09864b14df2115472896a828bf6b59a1a010da60ecd0ce6be8680a6a76f70a` |
| `sd-kv-master.sh` | — | — | — | `5751b6123b0a1a95ba09dd841e0bcd0091809dff3af0f6e2fb89afe6dfa88662` |
| `gen_decode_heavy_dataset.py` | — | — | — | `58d830386fe99e8cfcb6fee0f9852a45be074903a3b10362ee45ff7c9645a94f` |

Row format is one JSON object per line, single key — identical to `pd-kv-master`:

```json
{"text": "<instruction><aspect list><length mandate>"}
```

Aggregate payload: **3,930,906 chars / 760,820 real tokens** across the 10,000 rows. That is
**107.9× fewer tokens** than `pd-kv-master` (82,094,000) for the same row count.

---

## 2. Generator invocation

Exactly what `sd-kv-master.sh` runs:

```bash
/root/venv-aiperf/bin/python gen_decode_heavy_dataset.py \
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
  --tokenizer /root/.cache/huggingface/hub/models--meta-llama--Llama-3.3-70B-Instruct/snapshots/6f6073b423013f6a7d4d9f39144961bfbfbc386b/tokenizer.json \
  --out datasets/sd-kv-master.jsonl
```

`PYTHON`, `TOKENIZER`, and `OUT` are overridable environment variables. The interpreter **must** have
the `tokenizers` package — the tokenizer is a hard dependency, not an optional validator.

---

## 3. Full parameter table

### Prompt shape

| Parameter | Value | Description |
|---|---|---|
| `--buckets` | `60:0.2,75:0.6,95:0.2` | `exact_isl_tokens:weight`. Weights apply directly to **row count**. Every emitted row encodes to exactly one of these three values. |
| `--target-words` | `650` | Word count demanded by the closing mandate sentence. Overshoot above a 500-word floor. |
| `--osl-tokens` | `900` | Used **only** for the manifest's decode-KV arithmetic. Does not appear in, or alter, any prompt text. |

### Traffic distribution

| Parameter | Value | Description |
|---|---|---|
| `--n-prompts` | `10000` | Rows in the measured file. All distinct. |
| `--warmup-rows` | `200` | Rows in the warmup file, drawn from the same distribution with a disjoint seed stream. |
| `--seed` | `20260803` | Drives bucket assignment, opener/subject/aspect selection, and pool shuffles. Per-row RNG is `Random(seed × 1000003 + i)`; warmup uses `Random(seed × 7000003 + 500000 + j)`. |
| — reuse | none | No `--unique-frac` knob exists: this generator emits unique prompts only. |

### Fleet (manifest arithmetic only)

| Parameter | Value | Description |
|---|---|---|
| `--per-replica-tokens` | `370000` | Reusable KV tokens per replica, carried over from `pd-kv-master` for comparable KV math. |
| `--replicas` | `4` | Replica count; pool = 1,480,000 tok. |
| `--block-size` | `32` | vLLM KV block size, used for the blocks-per-request figures. |

### Bookkeeping

| Parameter | Value | Description |
|---|---|---|
| `--profile` | `sd-kv-master` | Label recorded in the manifest. |
| `--tokenizer` | *(required)* | Path to `tokenizer.json`. No default — the fit is exact, so the tokenizer must be explicit. |
| `--out` | `datasets/sd-kv-master.jsonl` | Measured-leg output path. Warmup and manifest paths derive from it. |

---

## 4. ISL: exact by construction

There is **no `--chars-per-token` parameter and no calibration pass**. Each prompt is assembled and
re-encoded until `len(tokenizer.encode(text, add_special_tokens=False).ids)` equals the bucket value.

| Bucket | Rows | Share | Weight | Realized ISL | sd within bucket | Prefill KV blocks (`ceil(n/32)`) |
|---|---|---|---|---|---|---|
| 60 tok | 1,952 | 19.52 % | 0.2 | exactly 60 | 0 | 2 |
| 75 tok | 6,043 | 60.43 % | 0.6 | exactly 75 | 0 | 3 |
| 95 tok | 2,005 | 20.05 % | 0.2 | exactly 95 | 0 | 3 |

Distinct ISL values across all 10,000 rows: `{60, 75, 95}`. Mean 76.08, median 75, sd 11.09,
min 60, max 95. Every row lies inside the requested 50–100 token window.

### Fitting procedure

```
head    = "<opener> how the <adj> <noun> <verb> the <adj> <noun> in <domain>."
aspects = " Cover <item>, <item>, ..., and <item>."      <- grown to fill the budget
tail    = " Respond in at least 650 words of continuous prose, with concrete
            examples, explicit trade-offs, and a closing summary."
```

1. **Coarse fill** — append aspect items while ≥2 tokens of budget remain. Each candidate is
   re-encoded in place; no per-item cost model is used, because the `and` in the list tail migrates
   as items are appended and would invalidate any standalone cost.
2. **Fine adjustment** — a 1-token adjective is prefixed onto one aspect item to close a 1-token gap.
   Every `(adjective, item)` pair is searched rather than sampled, since an adjective can retokenize
   the word after it and cost 2 instead of 1.
3. **Head re-draw** — a head whose length leaves an unfillable remainder is discarded and a new head
   drawn, up to `MAX_HEAD_ATTEMPTS = 40`. A row is never emitted at an approximate length.

Cost: **118,482 encode calls** for 10,200 rows (≈11.6 per row).

---

## 5. Prompt anatomy

Three rows quoted verbatim from `datasets/sd-kv-master.jsonl`, one per bucket, each re-encoded to
confirm the stated length:

**60 tokens**
> Give a complete, in-depth account of how the quantized routing table invalidates the saturated
> cache tier in batch scheduling. Cover sharding, latency, eviction ordering, and scheduling.
> Respond in at least 650 words of continuous prose, with concrete examples, explicit trade-offs,
> and a closing summary.

**75 tokens**
> Give a complete, in-depth account of how the oversubscribed block allocator propagates the
> preemptible prefill stage in admission control. Cover eviction, capacity headroom, cache
> residency, batching, replica affinity, saturation, throughput, latency, and fairness. Respond in
> at least 650 words of continuous prose, with concrete examples, explicit trade-offs, and a closing
> summary.

**95 tokens**
> Give a complete, in-depth account of how the pipelined cache tier throttles the quantized
> scheduler in autoscaling. Cover warmup behaviour, queue fairness, scheduling, eviction, admission
> control, eviction ordering, quantization, replica affinity, steady-state throughput, recovery,
> sharding, queueing, checkpointing, batching, fragmentation, and replication. Respond in at
> least 650 words of continuous prose, with concrete examples, explicit trade-offs, and a closing
> summary.

Vocabulary bank sizes: 10 openers, 14 domains, 12 adjectives, 14 nouns, 12 verbs, 32 aspect items,
14 one-token adjectives.

| Component | Present in | Description |
|---|---|---|
| Length mandate `at least 650 words` | 10,000 / 10,000 | Always the final sentence. |
| Trailing `and a closing summary.` | 10,000 / 10,000 | Confirms the mandate was never truncated by the fitter. |

---

## 6. KV math (decode-side)

Same architecture as `pd-kv-master`: 80 layers, 8 KV heads (GQA), head dim 128.

```
KV elements per token = 2 (K,V) x 80 x 8 x 128 = 163,840
fp8  (1 B/elem)       = 160 KiB per token
bf16 (2 B/elem)       = 320 KiB per token
```

**There is no reusable working set.** No prompt shares a prefix with another (§8), so nothing can be
placed inside a `per_replica < WS < pool` routing band and prefix-aware routing has no affinity
signal to act on. The KV that matters is what each in-flight request accumulates while generating.

Per-request KV, fp8, assuming OSL = 900:

| Bucket | Prefill tok | Prefill KV | Tok at completion | KV at completion | Blocks at completion |
|---|---|---|---|---|---|
| 60 | 60 | 9.38 MiB | 960 | 150.00 MiB | 30 |
| 75 | 75 | 11.72 MiB | 975 | 152.34 MiB | 31 |
| 95 | 95 | 14.84 MiB | 995 | 155.47 MiB | 32 |
| mean (76.08) | 76.08 | 11.89 MiB | 976.08 | 152.51 MiB | 31 |

Concurrency required to fill KV (mean request, 976 tok at completion):

```
one replica  370,000 / 976    =    379 concurrent requests
full pool  1,480,000 / 976    =  1,516 concurrent requests

prefill only, one replica   370,000 / 76.08  =  4,863 requests
   -> KV occupancy grows 11.8x over a request's lifetime (900 decode tok : 76 prefill tok)
```

Whole-dataset scale, for reference:

```
all 10,000 rows resident at completion   9,760,000 tok  =  1.45 TiB fp8   (the 1.48M-tok pool holds 15.2%)
all 10,000 prefills resident               760,820 tok  =  116.09 GiB fp8
```

---

## 7. Dataset statistics

All token counts measured with `meta-llama/Llama-3.3-70B-Instruct` `tokenizer.json`,
`add_special_tokens=False`, no chat template — the same accounting aiperf performs client-side.
Figures below come from re-reading the emitted file, independently of the generator's own counters.

### 7.1 ISL distribution

| ISL | Rows | Share |
|---|---|---|
| 60 | 1,952 | 19.52 % |
| 75 | 6,043 | 60.43 % |
| 95 | 2,005 | 20.05 % |

| mean | median | sd | min | max | distinct values | inside 50–100 |
|---|---|---|---|---|---|---|
| 76.08 | 75 | 11.09 | 60 | 95 | 3 | 10,000 / 10,000 |

Realized shares track the bucket weights closely (19.52 / 60.43 / 20.05 vs 0.2 / 0.6 / 0.2) because
weights apply to row draws directly. This differs from `pd-kv-master`, where weights applied to
distinct-prefix count and Zipf reuse skewed the realized request shares to 13.9 / 56.2 / 29.9.

### 7.2 Per-bucket composition

| Bucket | Rows | Chars mean | Chars range | Prompt words mean | Aspect items mean | Aspect items range |
|---|---|---|---|---|---|---|
| 60 | 1,952 | 310.2 | 280–349 | 43.9 | 3.8 | 1–7 |
| 75 | 6,043 | 387.7 | 350–426 | 51.7 | 9.1 | 6–12 |
| 95 | 2,005 | 490.0 | 454–526 | 62.0 | 16.2 | 13–20 |

The aspect-item count absorbs the variance in head length, which is what keeps total ISL exact — hence
the wide per-bucket item ranges against a fixed token total.

| Series | mean | min | max | total |
|---|---|---|---|---|
| Chars per row | 393.1 | 280 | 526 | 3,930,906 |
| Prompt words per row | 52.2 | 40 | 67 | — |
| Tokens per row | 76.08 | 60 | 95 | 760,820 |

### 7.3 Inter-prompt distribution (reuse)

| Class | Distinct keys | Requests | Share |
|---|---|---|---|
| Unique prompts | 10,000 | 10,000 | 100 % |
| Reused prompts | 0 | 0 | 0 % |

Uniqueness verified on the emitted text: **10,000 / 10,000 distinct**. There is no Zipf popularity
law, no `min-repeats` floor, and no reuse-distance distribution — every key occurs exactly once.

### 7.4 Intra-prompt distribution (shared prefix)

There is no shared-prefix / unique-tail split to report: no row has a reusable prefix. Measured
prefix-collision depth at KV-block granularity:

| Leading window | Distinct values across 10,000 rows | Largest colliding group | Rows colliding with ≥1 other |
|---|---|---|---|
| **32 tokens** (one KV block) | **10,000** | **1** | **0 (0.00 %)** |
| 16 tokens | 9,111 | 10 | — |
| 8 tokens | 219 | 1,022 | — |

The first full KV block is unique for every row, so **prefix-cache hit rate is zero by construction**,
not merely small. Sharing only appears below block granularity (the 8-token window covers the opener
and part of the subject phrase), where vLLM cannot reuse anything.

### 7.5 Vocabulary distributions

Head domain, over 10,000 rows (14 values, expected 714 each):

| Domain | Rows | Domain | Rows |
|---|---|---|---|
| failure recovery | 754 | network fabric design | 713 |
| admission control | 742 | cluster scheduling | 704 |
| load balancing | 738 | model parallelism | 703 |
| capacity planning | 736 | KV cache management | 702 |
| batch scheduling | 733 | observability | 698 |
| storage tiering | 729 | request routing | 691 |
| | | inference serving | 684 |
| | | autoscaling | 673 |

Range 673–754 against an expected 714 (sd ≈ 26), i.e. within ±1.6 sd. Openers: all 10 present.

---

## 8. Fingerprint / routing check

Verified against the real gateway hasher, `compute_prefix_context` from
`cogniware.platform.api_gateway.prefix_hashing` (pure local hashing — no server involved):

```
gateway single-turn window      2,048 chars
hashed prefix_chars per row     280 - 526     <- the prompt is shorter than the window, so the
                                                 ENTIRE prompt is the fingerprint
distinct fingerprints           10,000 / 10,000 rows
keys with >1 occurrence         0
```

Every request fingerprints uniquely. Consequences, stated plainly: this dataset gives a prefix-aware
router nothing to cluster on, and it gives an internal prefix cache nothing to hit. It exercises
scheduling, batching, and decode throughput.

---

## 9. Warmup file

`datasets/sd-kv-master.warmup.jsonl`

| Property | Value |
|---|---|
| Rows | 200 |
| ISL values | 60 (41 rows) / 75 (110) / 95 (49) |
| Total tokens | 15,365 |
| Mean tokens/row | 76.83 |
| Mean chars/row | 397.4 |
| Total chars | 79,481 |
| Unique | 200 / 200 |
| **Overlap with the measured file** | **0 rows** |

This file makes nothing KV-resident — there are no shared prefixes to warm. It exists because
`run_aiperf-report.sh:44` exits 1 if a `.warmup.jsonl` is not present beside the dataset, and to
bring the server to steady state before the measured legs.

---

## 10. Reproduction

```bash
cd /root/cw-eval/custom-datasets

# rebuild (byte-identical, ~13 s)
./sd-kv-master.sh

# override interpreter / tokenizer / output
PYTHON=/path/to/python TOKENIZER=/path/to/tokenizer.json OUT=/tmp/x.jsonl ./sd-kv-master.sh

# any generator flag passes through
./sd-kv-master.sh --n-prompts 2000 --target-words 800

# use with the runner -- see section 11 about OSL first
CUSTOM_DATASET=$(pwd)/datasets/sd-kv-master.jsonl ../aiperf-cw/run_aiperf-report.sh
```

| Purpose | Interpreter | Requirement |
|---|---|---|
| Generation (tokenizer in the loop) | `/root/venv-aiperf/bin/python` | `tokenizers` + `Llama-3.3-70B-Instruct/tokenizer.json` |
| Independent ISL / collision verification | `/root/venv-aiperf/bin/python` | same |
| Gateway fingerprint check | `/root/cip/.venv/bin/python` | `fastapi`, `PYTHONPATH=/root/cip/src` |

Tokenizer path used:

```
/root/.cache/huggingface/hub/models--meta-llama--Llama-3.3-70B-Instruct/
  snapshots/6f6073b423013f6a7d4d9f39144961bfbfbc386b/tokenizer.json
```

---

## 11. OSL: what is and is not guaranteed

**Guaranteed by this dataset.** Every one of the 10,000 prompts ends with
`Respond in at least 650 words of continuous prose, with concrete examples, explicit trade-offs, and
a closing summary.` — verified present and final in 10,000 / 10,000 rows. 650 words is an overshoot
above a 500-word floor; at typical English rates it corresponds to roughly 850–900 tokens.

**Not guaranteed, and not measured.** No request was issued to any model to confirm realized answer
length. There is no measured OSL distribution in this document because none was collected.

**Overridden by the runner.** `run_aiperf-report.sh:83-86` sends:

```
--extra-inputs max_tokens:$OSL
--extra-inputs min_tokens:$OSL
--extra-inputs ignore_eos:true
```

With `min_tokens` and `ignore_eos:true`, output length is pinned to exactly `$OSL` tokens and the
prompt's mandate has no effect whatsoever. To run this dataset as intended:

| Goal | Action |
|---|---|
| Deterministic OSL matching the prompt's intent | set `OSL=900` in `run_aiperf-report.sh` (default is `1000`) |
| Let the prompt actually drive length | remove the `min_tokens` and `ignore_eos` extra-inputs; keep `max_tokens` as a ceiling |
| Measure whether the mandate works | run the second variant and read `output_tokens_per_request` from the report |

---

## 12. Contrast with `pd-kv-master`

| Property | `pd-kv-master` | `sd-kv-master` |
|---|---|---|
| ISL | 7,802.8 / 8,194.5 / 8,426.2 (means, ±70 spread) | 60 / 75 / 95 (**exact**, sd 0) |
| Mean ISL | 8,209.4 | 76.08 (107.9× smaller) |
| ISL method | `--chars-per-token 6.1136`, calibrated over 2 passes | tokenizer in the loop, no estimate |
| Intra-prompt split | 80 / 20 shared-prefix / unique-tail (realized 0.7991) | no split; no shared prefix |
| Inter-prompt reuse | 80 % reuse over 182 keys, Zipf(1.1), hottest key 16.1 % of stream | 0 % reuse, 10,000 unique keys |
| Distinct fingerprints | 2,182 | 10,000 |
| Prefix-cache hits | 182 keys carry 8,000 / 10,000 requests | zero (0 first-block collisions) |
| KV working set | 1,191,744 tok, in-band at 3.22× replica / 0.805× pool | none |
| Dominant cost | prefill | decode |
| File size | 480 MB | 3.9 MB |
| Generator | `gen_rag_kv_dataset.py` (stdlib only) | `gen_decode_heavy_dataset.py` (needs `tokenizers`) |

---

## 13. Pre-run checks

- Set `OSL` deliberately (§11). Left at the default, a run reports OSL 1000 regardless of the 650-word
  mandate.
- Drive **concurrency**, not working set: ~379 concurrent requests fill one 370,000-token replica at
  OSL 900, ~1,516 fill the pool. The `CONCURRENCIES` array in the runner is the knob that matters here.
- Expect a 0 % prefix-cache hit rate and no routing affinity. A KV-reuse or prefix-routing metric
  measured on this dataset should read as a floor, not a regression.
- The measured file is 3.9 MB and loads in well under a second; no dataset-load allowance needed.
