# `pd-kv-master` — dataset specification

Long-context, prefix-heavy load-test dataset for **8×H200 / Llama-3.3-70B (bf16 weights + fp8 KV)**.
ISL is spread across three buckets (~7800 / ~8200 / ~8440 tokens) over a fixed 1.19 M-token KV
working set.

| | |
|---|---|
| Builder | `pd-kv-master.sh` |
| Generator | `gen_rag_kv_dataset.py` (profile label `pd-kv-master`) |
| Seed | `20260803` (byte-identical on every rebuild) |
| Built | 2026-08-03 |
| Build time | 5.8 s |
| Target fleet | 8×H200, Llama-3.3-70B, bf16 weights, fp8 KV, block size 32 |
| Routing domains in band | TP2×DP4, TP2×DP2, TP1×DP8, TP1×DP4 |

---

## 1. Output files

| File | Rows | Bytes | On disk | SHA-256 |
|---|---|---|---|---|
| `datasets/pd-kv-master.jsonl` | 10,000 | 503,017,476 | 480 MB | `1cea4442450960f4acad59cc97998146ebc0c38ba444ed3c2da1b1ee0e6c2c41` |
| `datasets/pd-kv-master.warmup.jsonl` | 182 | 7,324,332 | 7.0 MB | `9755420de5588b71d96ecc7d5d1a525a25a9dba3070e1faa8c07ec3ee40d065c` |
| `datasets/pd-kv-master.manifest.json` | — | 1,485 | 1.5 K | `d4cc8b4507a8695af093511ffc180f2ad5453cc778665b68460ee7b65d77da7f` |
| `pd-kv-master.sh` | — | — | — | `1a2939fdfac5a85181a9bec6378ac40e6ad8fbc071e3de2cbfe167267e09087d` |

Row format is one JSON object per line, single key:

```json
{"text": "<shared prefix document><unique tail>"}
```

Aggregate payload: **502,219,330 chars / ~82,094,000 real tokens** across the 10,000 rows.

---

## 2. Generator invocation

Exactly what `pd-kv-master.sh` runs:

```bash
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
  --out datasets/pd-kv-master.jsonl
```

---

## 3. Full parameter table

### Fleet / KV band

| Parameter | Value | Description |
|---|---|---|
| `--per-replica-tokens` | `370000` | Reusable KV tokens one replica holds; band **floor**. Nominally `num_gpu_blocks × block_size`. Rounded — `370000 / 32 = 11562.5`, so the literal block count is 11,562 (369,984 tok). |
| `--replicas` | `4` | Addressable replicas one gateway routes across (DP degree / endpoint count). |
| `--block-size` | `32` | vLLM KV block size in tokens. All prefix lengths are whole multiples of this. |
| `--target-ws-tokens` | `1190000` | Requested sum of distinct reusable prefix tokens. Realized: 1,191,744. |
| — pool (derived) | `1480000` | `per_replica × replicas`; band **ceiling**. |

### Prompt shape

| Parameter | Value | Description |
|---|---|---|
| `--buckets` | `6240:0.2,6560:0.6,6752:0.2` | `shared_prefix_tokens:weight`. Weights apply to **distinct-prefix count**, not request count. Listed ascending; the middle entry (`6560`) is the length used for every one-shot prompt. |
| `--shared-frac` | `0.8` | Fraction of each prompt that is shared prefix. Tail sized as `round(prefix × 0.25)`. Total prompt length floats at `1.25 × prefix`. |
| `--target-prompt-tokens` | *(unset)* | Fixed-total mode disabled. Manifest mode is `fixed-split`. |
| `--question-tokens` | `48` *(unused)* | Legacy RAG tail size; inactive whenever `--shared-frac` is set. |
| `--chars-per-token` | `6.1136` | Char↔token ratio used to render text to a target token length. Set equal to the measured chars/token of this synthetic English under the Llama-3.3 tokenizer (§8). |

### Traffic distribution

| Parameter | Value | Description |
|---|---|---|
| `--n-prompts` | `10000` | Total rows in the measured file. |
| `--unique-frac` | `0.2` | Fraction that are one-shot cold-miss prompts → 2,000 one-shot, 8,000 reuse. |
| `--min-repeats` | `3` | Guaranteed reuses per distinct prefix. Floor = `3 × 182 = 546` ≤ 8,000. Realized minimum is 8. |
| `--dist` | `zipf` | Popularity law across distinct prefixes. |
| `--zipf-s` | `1.1` | Zipf exponent. Popularity rank is decorrelated from prefix length by a seeded shuffle. |
| `--seed` | `20260803` | Drives prefix lengths, document text, popularity ranks, and tail text. |

### Bookkeeping

| Parameter | Value | Description |
|---|---|---|
| `--profile` | `pd-kv-master` | Label recorded in the manifest. |
| `--out` | `datasets/pd-kv-master.jsonl` | Measured-leg output path. |
| `--emit-warmup` | on (default) | Also writes `<out>.warmup.jsonl`. |
| `--cip-src` | `$CIP_SRC` | Optional gateway-fingerprint self-check (skipped at build time — no `fastapi` in system python; run separately per §7). |

---

## 4. Bucket → prefix → ISL mapping

| Bucket target ISL | Prefix (tok) | Prefix blocks | Tail (tok) | Nominal ISL | Measured mean ISL | Bucket weight |
|---|---|---|---|---|---|---|
| 7800 | 6240 | 195 | 1560 | 7800 | **7802.8** | 0.2 |
| 8200 | 6560 | 205 | 1640 | 8200 | **8194.5** | 0.6 |
| 8450 | 6752 | 211 | 1688 | 8440 | **8426.2** | 0.2 |

The 8450 bucket lands at 8440: `0.8 × 8450 = 6760` is not a multiple of 32, and 6752 is the nearest
block-aligned prefix holding the split at exactly 80/20 (6784 would give ~8480).

### Distinct-prefix inventory

| Prefix (tok) | Distinct prefixes | Share of prefixes | Working-set tokens | Share of WS |
|---|---|---|---|---|
| 6240 | 32 | 17.6 % | 199,680 | 16.8 % |
| 6560 | 108 | 59.3 % | 708,480 | 59.4 % |
| 6752 | 42 | 23.1 % | 283,584 | 23.8 % |
| **total** | **182** | 100 % | **1,191,744** | 100 % |

---

## 5. Working-set math

```
distinct prefixes                 182
sum of distinct prefix tokens     1,191,744 tok        (= working set, WS)
average prefix                    1,191,744 / 182  =  6,548.0 tok
WS in KV blocks                   1,191,744 / 32   =  37,242 blocks

band floor  (one replica)         370,000 tok
band ceiling (pool = 370k × 4)    1,480,000 tok
WS / per-replica                  1,191,744 / 370,000    =  3.221x
WS / pool                         1,191,744 / 1,480,000  =  0.805x
in-band                           370,000 < 1,191,744 < 1,480,000   -> TRUE

prefixes that fit in one replica  370,000 / 6,560   =  56.4
prefixes that fit in the pool     1,480,000 / 6,560 =  225.6
```

Every distinct prefix is reused ≥ 8 times, so the entire 1,191,744-token working set is hot.

---

## 6. KV cache math

Llama-3.3-70B-Instruct architecture (from `config.json`): 80 layers, 64 attention heads,
**8 KV heads** (GQA), head dim 128.

```
KV elements per token   = 2 (K,V) x 80 layers x 8 kv_heads x 128 head_dim
                        = 163,840 elements/token

fp8  (1 B/elem)         = 163,840 B  =  160 KiB per token
bf16 (2 B/elem)         = 327,680 B  =  320 KiB per token
```

Figures below are for a whole model replica (all 80 layers). Under TP=N each GPU carries 1/N.

| Quantity | Tokens | fp8 KV | bf16 KV |
|---|---|---|---|
| Per-replica capacity (floor) | 370,000 | 56.46 GiB | 112.92 GiB |
| Working set (WS) | 1,191,744 | **181.85 GiB** | 363.69 GiB |
| Pool capacity (ceiling) | 1,480,000 | 225.83 GiB | 451.66 GiB |

Per-request KV footprint:

| Bucket | Prefix tok | Prefix KV (fp8) | Full prompt tok | Full prompt KV (fp8) |
|---|---|---|---|---|
| 7800 | 6240 | 0.952 GiB | 7800 | 1.190 GiB |
| 8200 | 6560 | 1.001 GiB | 8200 | 1.251 GiB |
| 8440 | 6752 | 1.030 GiB | 8440 | 1.288 GiB |

At ~1 GiB of prefix KV per request, one 370,000-token replica holds **~56 full prefixes**
concurrently; the 4-replica pool holds **~226**.

---

## 7. Dataset statistics (measured with the real tokenizer)

All token counts below come from `meta-llama/Llama-3.3-70B-Instruct` `tokenizer.json` with
`add_special_tokens=False` and **no chat template** — the same accounting aiperf performs
client-side, so these are the numbers that appear on CogniScore.

### 7.1 ISL / prefix / tail distributions (n = 10,000)

| Series | mean | sd | min | p1 | p5 | p25 | p50 | p75 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **ISL (total)** | 8209.4 | 194.2 | 7735 | 7772 | 7796 | 8173 | 8203 | 8409 | 8443 | 8470 | 8522 |
| **Shared prefix** | 6559.7 | 154.6 | 6193 | 6207 | 6234 | 6533 | 6554 | 6720 | 6734 | 6768 | 6794 |
| **Unique tail** | 1649.7 | 41.3 | 1525 | 1550 | 1563 | 1635 | 1651 | 1682 | 1707 | 1718 | 1748 |

The ±70-token spread inside each bucket is real-tokenizer variance across document content. The
prefix **token** length is constant per distinct prefix across all its reuses.

### 7.2 ISL histogram (50-token bins)

| Bin | Requests | Share | |
|---|---|---|---|
| 7700–7749 | 5 | 0.05 % | ` ` |
| 7750–7799 | 585 | 5.85 % | `######` |
| 7800–7849 | 781 | 7.81 % | `########` |
| 7850–7899 | 17 | 0.17 % | ` ` |
| 8050–8099 | 1 | 0.01 % | ` ` |
| 8100–8149 | 260 | 2.60 % | `###` |
| 8150–8199 | 3065 | 30.65 % | `###############################` |
| 8200–8249 | 2141 | 21.41 % | `#####################` |
| 8250–8299 | 153 | 1.53 % | `##` |
| 8350–8399 | 194 | 1.94 % | `##` |
| 8400–8449 | 2459 | 24.59 % | `#########################` |
| 8450–8499 | 336 | 3.36 % | `###` |
| 8500–8549 | 3 | 0.03 % | ` ` |

Three separated modes, with empty bins at 7900–8049 and 8300–8349.

### 7.3 Per-bucket breakdown

| Bucket | Requests | Share of stream | Distinct keys | One-shot requests | ISL mean | ISL sd | ISL p5 / p50 / p95 | ISL range | Prefix mean | Tail mean | Split |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 7800 | 1,388 | 13.9 % | 32 | 0 | 7802.8 | 20.6 | 7768 / 7803 / 7836 | 7735–7875 | 6235.4 | 1567.4 | 0.7991 |
| 8200 | 5,620 | 56.2 % | 2,108 | 2,000 | 8194.5 | 26.6 | 8151 / 8194 / 8240 | 8087–8297 | 6548.4 | 1646.1 | 0.7991 |
| 8440 | 2,992 | 29.9 % | 42 | 0 | 8426.2 | 19.6 | 8397 / 8424 / 8463 | 8357–8522 | 6731.5 | 1694.7 | 0.7989 |

The 8200 bucket's 2,108 distinct keys are 108 reusable prefixes + 2,000 one-shot prompts. Request
shares (13.9 / 56.2 / 29.9) differ from the bucket weights (0.2 / 0.6 / 0.2): all 2,000 one-shots
render at the middle length, and Zipf(1.1) over 182 prefixes concentrates traffic on a handful of
keys — the single hottest prefix sits in the 8440 bucket.

### 7.4 Intra-prompt distribution (shared prefix vs unique tail)

Realized split, measured in real tokens as `prefix / total`:

| Statistic | Value |
|---|---|
| Target (`--shared-frac`) | 0.8000 |
| Mean realized | **0.7991** |
| Standard deviation | 0.0013 |
| Min | 0.7938 |
| Median | 0.7991 |
| Max | 0.8051 |
| Manifest (generator's estimate) | 0.800 (min 0.800, max 0.800) |

Per bucket the split is 0.7991 / 0.7991 / 0.7989 — flat across all three ISL modes. Mean absolute
composition: **6559.7 tok shared + 1649.7 tok unique**.

Each prompt's tail begins at the marker `\n\n\n\n[user turn <n>] `, placed ~40,000 chars into the
prompt — far past the 2,048-char gateway fingerprint window (512-char margin required; the smallest
document is 6240 × 6.1136 ≈ 38,148 chars).

### 7.5 Inter-prompt distribution (reuse vs one-shot)

| Class | Distinct keys | Requests | Share of stream |
|---|---|---|---|
| Reusable prefixes (`DOC-nnnn`) | 182 | 8,000 | 80.0 % |
| One-shot prompts (`MEMO-nnnnn`) | 2,000 | 2,000 | 20.0 % |
| **Total distinct fingerprints** | **2,182** | 10,000 | 100 % |

Every one-shot key occurs exactly once.

Repeats per reusable prefix:

| mean | min | p5 | p25 | p50 | p75 | p95 | max |
|---|---|---|---|---|---|---|---|
| 44.0 | 8 | 9 | 10 | 14 | 27 | 131 | **1,608** |

Popularity concentration:

| Hottest keys | Requests | Share of full stream | Share of reuse traffic |
|---|---|---|---|
| top 1 | 1,608 | 16.1 % | 20.1 % |
| top 5 | 3,470 | 34.7 % | 43.4 % |
| top 10 | 4,332 | 43.3 % | 54.1 % |
| top 20 | 5,183 | 51.8 % | 64.8 % |
| top 50 | 6,297 | 63.0 % | 78.7 % |
| top 100 | 7,168 | 71.7 % | 89.6 % |
| top 182 | 8,000 | 80.0 % | 100 % |

### 7.6 Reuse distance (requests between consecutive uses of the same key)

| n gaps | mean | min | p5 | p25 | p50 | p75 | p95 | max |
|---|---|---|---|---|---|---|---|---|
| 7,818 | 58.3 | 2 | 2 | 4 | 19 | 105 | 182 | 182 |

Back-to-back repeats of the same key: **0** (minimum gap is 2). Hot keys are maximally spaced by a
max-heap reorganization, and one-shots scatter through the timeline. Hottest key `DOC-0151`:
1,608 uses, mean gap 4.90, median gap 2, max gap 182.

### 7.7 Character-level stats

| Series | mean | min | max | total |
|---|---|---|---|---|
| Measured rows | 50,222 | 47,659 | 51,600 | 502,219,330 |
| Warmup rows | 40,165 | — | — | — |

---

## 8. ISL calibration record

`--chars-per-token` is the calibration knob. Two full passes were run:

| Pass | `--chars-per-token` | Rows measured | Measured real chars/token | Bucket 7800 | Bucket 8200 | Bucket 8440 | Overall mean ISL |
|---|---|---|---|---|---|---|---|
| 1 | 5.9 (inherited from `chat-master`) | 1,000 | 6.1136 | 7533.3 | 7911.8 | 8141.9 | 7910.2 |
| 2 | **6.1136** | 1,000 | 6.1148 | 7803.7 | 8196.4 | 8435.2 | 8194.7 |
| 2 (final) | **6.1136** | 10,000 | 6.1148 | **7802.8** | **8194.5** | **8426.2** | **8209.4** |

Pass 1 landed ~3.5 % low across all buckets. Setting `--chars-per-token` to the measured chars/token
of the generated text places realized ISL on `1.25 × prefix`. Re-run this calibration if
`--buckets`, `--seed`, `--target-ws-tokens`, or the sentence bank changes.

---

## 9. Fingerprint / clustering verification

Verified against the real gateway hasher, `compute_prefix_context` from
`cogniware.platform.api_gateway.prefix_hashing` (keys on `chat_history_prefix_hash`, the single-turn
leading-2,048-char digest):

```
distinct fingerprints          2,182   (expected 2,182 = 182 reusable + 2,000 one-shot)
keys with >1 occurrence          182   (expected 182)
requests landing on reused keys 8,000 / 10,000
top-5 key occurrence counts     1608, 752, 482, 352, 276
```

Run with `/root/cip/.venv/bin/python` (the system python lacks `fastapi`, which is why the in-build
check reported `skipped`).

---

## 10. Warmup file

`datasets/pd-kv-master.warmup.jsonl` — one first-touch row per distinct reusable prefix, no
one-shots, no Zipf weighting.

| Property | Value |
|---|---|
| Rows | 182 |
| Total tokens | 1,195,567 |
| Mean tokens/row | 6,569.0 |
| Min / max tokens | 6,223 / 6,824 |
| Mean chars/row | 40,165 |

Each row is the shared document plus a one-sentence acknowledgement tail, so the leading 2,048 chars
— and therefore the fingerprint and the `prefix // 32` KV blocks — are identical to the measured
legs. The 1,195,567 figure is real-tokenizer tokens over all 182 rows (document + acknowledgement),
against a nominal working set of 1,191,744 in the generator's own token accounting; the two are
measured in different units and are not directly differenced.

---

## 11. Reproduction

```bash
cd /root/cw-eval/custom-datasets

# rebuild (byte-identical, ~6 s)
./pd-kv-master.sh

# rebuild elsewhere / override any flag
OUT=/path/to/out.jsonl ./pd-kv-master.sh --n-prompts 20000

# use with the runner (warmup path auto-derives from the dataset name)
CUSTOM_DATASET=$(pwd)/datasets/pd-kv-master.jsonl ../aiperf-cw/run_aiperf-report.sh
```

Verification tooling used for this document:

| Purpose | Interpreter | Requirement |
|---|---|---|
| Real-tokenizer ISL / split stats | `/root/venv-aiperf/bin/python` | `tokenizers` + `Llama-3.3-70B-Instruct/tokenizer.json` |
| Gateway fingerprint check | `/root/cip/.venv/bin/python` | `fastapi`, `PYTHONPATH=/root/cip/src` |
| Generation | system `python3` | stdlib only |

Tokenizer path used:

```
/root/.cache/huggingface/hub/models--meta-llama--Llama-3.3-70B-Instruct/
  snapshots/6f6073b423013f6a7d4d9f39144961bfbfbc386b/tokenizer.json
```

---

## 12. Pre-run checks

- `num_gpu_blocks × block_size` on the target deployment against the 370,000-token floor; TP1×DP4's
  1,480,000-token pool is the binding ceiling, TP2's ~960,000-token figure the binding floor.
- Concurrency against the ~56-prefix-per-replica residency figure (§6).
- Serve `pd-kv-master.warmup.jsonl` before the measured legs.
- 182 routing keys carry all reuse traffic (`chat-master` has 1,329 at the same working set).
