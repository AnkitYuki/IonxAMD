# custom-datasets — config-aware KV/prefix load-test datasets

Deterministic AIPerf load-test datasets for **CogniKV** and **KV-aware routing (CIP)** on
Llama-3.3-70B. Every dataset is produced by one generator (`gen_rag_kv_dataset.py`) and one
`make_*.sh` recipe, and is consumed by the runner `../aiperf-cw/run_aiperf-report.sh`.

The datasets are engineered around a single idea: **make the reusable working set bracket the KV
pool**, so that prefix-aware routing has something to win (see [The core
invariant](#the-core-invariant)). On top of that we shape the traffic to look like a real workload
— here, a **customer-support chat**.

## The two datasets

| Recipe | Output | Fleet | ISL | Role |
|---|---|---|---|---|
| **`make_chat-master.sh`** | `datasets/chat-master-8xh200.jsonl` | 8×H200, TP2×DP4 (and tiled TP/DP variants) | **~1000 tok/req** | **Headline.** Customer-support chat mimic; the runner default. |
| `make_chatbot.sh` | `datasets/chatbot-sweet-8xh100-2xtp4.jsonl` | 8×H100, 2× vLLM TP4/DP1 behind haproxy | ~1525 tok/req | 8×H100 reference (kept, not default). |

Each recipe emits **three** files next to `--out`:

- `<name>.jsonl` — the measured legs (one `{"text": ...}` per line, AIPerf `single_turn`).
- `<name>.warmup.jsonl` — one first-touch per distinct reusable prefix; run **before** the measured
  legs so cold-cache misses don't bias the hit rate (see [The warmup](#the-warmup)).
- `<name>.manifest.json` — the realized distribution + working-set-vs-pool audit.

## The `datasets/` folder is git-ignored — regenerate on clone

The `.jsonl` files are large (100s of MB) and **deterministic** (fixed `--seed` ⇒ byte-identical
output), so they are **not committed** (`.gitignore`: `custom-datasets/datasets/*`). What ships is
the generator + the `make_*.sh` recipes. On a fresh clone, rebuild:

```bash
cd custom-datasets && ./make_chat-master.sh     # ~2s; writes datasets/chat-master-8xh200.{jsonl,warmup.jsonl,manifest.json}
```

Same seed ⇒ the exact same bytes (verified: SHA-256 of a rebuild matches). The runner refuses to
start with a clear "regenerate" message if the file is missing.

---

# chat-master — the customer-support chat mimic

`chat-master` reproduces the token-level shape of a **customer-support conversation** turn sent to
`/v1/chat/completions`, sized so it reports **~1000 input tokens per request** — an apples-to-apples
match to the synthetic `ISL=1000` baseline.

## What a support turn actually is

When a support chat is `N` turns deep, the client resends the **whole conversation** each turn:

```
 ┌─────────────────────────────────────────────────────────────┐  ← identical every turn:
 │ system/persona/policy prompt  +  retrieved KB / order info    │    routes to a home replica and
 │ +  all prior conversation turns                               │    is a prefix-cache HIT
 └─────────────────────────────────────────────────────────────┘
 ┌──────────────────────────────┐                                  ← the ONLY new part:
 │ latest customer message       │                                    recomputed every turn
 └──────────────────────────────┘
```

Two facts drive the design:

1. **The reusable context dominates.** System prompt + KB snippets + history are large and *stable*
   across the conversation — they're exactly what a prefix cache / KV-aware router should reuse.
2. **The latest customer message is short.** "Still haven't gotten my refund for #12345, can you
   escalate?" is ~30–50 tokens. It's the only part that must be recomputed.

So a realistic support turn is **high-shared**: ~85–95% of the prompt is cacheable context, and only
a small tail is fresh. (A 63/70% split — which we started with — would imply a ~250–370-token
"latest message" every turn; that reads like doc-QA or co-writing, not support.)

## How that maps to the generator's three axes

| Real-workload property | Generator axis | chat-master value |
|---|---|---|
| Context is reused across turns / conversations | **inter-prompt** reuse (`--unique-frac`) | 80% reuse / 20% brand-new one-shots |
| Some contexts are far more popular than others | popularity law (`--dist zipf --zipf-s`) | Zipf(1.1) — realistic hot tail |
| Short latest message over large stable context | **intra-prompt** split | **varies** ~79 / 89 / 95% shared |
| A support turn is ~1000 input tokens here | **total length** (`--target-prompt-tokens`) | **frozen** ~1000 tok (ISL) |

The interesting move is the last two together: we **freeze the total** and let the **split vary**.
Each distinct context (prefix) has a fixed length (800 / 896 / 960 tok) but the same ~1007-token
total, so the split (`shared / total`) lands at ~79 / 89 / 95%. That spread captures the real mix —
a longer detailed opening message, a typical turn, and short one-line follow-ups — weighted toward
the short follow-ups that dominate support traffic. Crucially, **each prefix keeps a constant length
across all its reuses**, so KV/prefix reuse is preserved; only the ratio varies *between* prefixes.

## The exact parameters, and why

From `make_chat-master.sh`:

```bash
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
  --replicas 4
```

| Param | Value | Why this value for chat-master |
|---|---|---|
| `--per-replica-tokens` | `370000` | Measured KV capacity of one **TP1** H200 replica (fp8 KV) = `num_gpu_blocks × block_size`. This is the **floor** of the routing band. *Validate on your deployment.* |
| `--replicas` | `4` | Replicas one gateway routes across in the reference domain (TP1×DP4 tiled ×2). Sets the **pool** = `per_replica × replicas` = 1.48M — the band **ceiling**. |
| `--target-ws-tokens` | `1190000` | Reusable working set. Placed **inside** `(370k, 1.48M)` at 3.22× per-replica / 0.80× pool — the differentiation band where scatter routing thrashes but prefix-aware routing keeps a high hit rate. 1.19M is chosen to also stay in-band for TP2 domains (see [portability](#portability-across-tpdp)). |
| `--buckets` | `800:0.25,896:0.35,960:0.40` | The **shared-prefix (context) lengths**, block-aligned, `len:weight`. Three sizes → three splits at a fixed total; weighted toward the largest (shortest tail = most common support turn). Every size exceeds the 2048-char fingerprint window (see [invariant](#the-core-invariant)). |
| `--target-prompt-tokens` | `1007` | **Freeze the total prompt** at this many tokens (tail = `target − shared`), which is what makes ISL land on ~1000. Calibrated against the **real Llama-3.3 tokenizer at this exact config** → mean **999.6** / median **1000** over 20k. Overrides `--shared-frac`. |
| `--chars-per-token` | `5.9` | Char↔token ratio used to render text to a target token length. 5.9 matches this synthetic English under the Llama tokenizer; it's a sizing estimate, so ISL is still calibrated against the real tokenizer via `--target-prompt-tokens`. |
| `--block-size` | `32` | vLLM KV block size. Prefix lengths are rounded up to whole blocks so "working set in tokens" == "blocks × 32", and physical reuse is `shared // 32` blocks. |
| `--n-prompts` | `20000` | Total measured prompts — enough that the concurrency sweep (up to 2048) runs many requests per phase without exhausting the file. |
| `--unique-frac` | `0.2` | 20% of prompts are truly one-shot (brand-new context). This is the **cold-miss floor** real traffic always has; it keeps the benchmark honest (a router can't score 100% hit rate). |
| `--min-repeats` | `3` | Every reusable prefix is touched ≥3× (before Zipf adds more), so the **entire** working set stays hot even under skew — you're measuring routing over the whole set, not just the head. |
| `--dist` / `--zipf-s` | `zipf` / `1.1` | Popularity law over the prefix pool. Zipf(1.1) gives a realistic hot tail (some contexts hammered — here up to 2106×, e.g. a trending issue/FAQ) instead of a flat uniform probe. |
| `--seed` | `20260720` | Fixes every random draw ⇒ byte-identical regeneration. |

**Realized shape** (from the manifest): 1329 distinct contexts, shared 800–960 (avg 896) tok, split
0.79–0.96 (avg 0.887), tail avg ~114 tok, total avg ~1007 gen-tok → **real ISL mean 999.6, median
1000**; 16000 reuse / 4000 one-shot; WS 1.19M (in-band, 0.80× pool).

## It should read ~1000 ISL / input tok/req on CogniScore

AIPerf computes the reported **Input Sequence Length** client-side: it tokenizes the prompt text
with `add_special_tokens=False` and **no chat template** (`aiperf/records/inference_result_parser.py`
→ `Tokenizer` with `add_special_tokens=False`). So the number on CogniScore == the tokenized prompt
text — the same client-side path the synthetic run uses. That's why `--target-prompt-tokens 1007`
lands the **mean input_tokens_per_request at ~1000** (999.6, median 1000), matching a synthetic
`ISL=1000` run.

> **Re-calibrate if you change the recipe.** The mean is **occurrence-weighted** (Zipf hot prefixes
> dominate), so it depends on buckets, seed, and working set — not just `--target-prompt-tokens`.
> If you change any of those, re-measure and nudge `--target-prompt-tokens` (a small proxy sample
> will mislead you; calibrate at the full config). OSL is unchanged — it's still governed by the
> runner's `--extra-inputs max_tokens/min_tokens/ignore_eos`.

## The warmup

`chat-master-8xh200.warmup.jsonl` has exactly **one row per distinct reusable prefix (1329)** — the
shared context followed by a one-line acknowledgment. Run it first (the runner does this
automatically when `USE_CUSTOM_DATASET=1`):

- **Why:** first touch of a prefix pays full prefill over `S` tokens + KV allocation and picks the
  home replica. Every later touch is a prefix-cache **hit** (only the short tail is prefilled, TTFT
  drops sharply). Without warmup the early measured requests pay that cold cost and drag the average
  → you'd be measuring allocation, not routing.
- **Coherence (verified):** every warmup row shares its **leading 2048 chars** with a measured
  prompt, so it produces the *same gateway fingerprint* → warms the *same* home replica and the
  *same* `S // 32` KV blocks the measured legs reuse.
- **One-shots are intentionally not warmed:** the 4000 one-shot contexts stay cold, exactly as they
  would in real traffic.
- The warmup leg's own ISL is lower (~908) because its tail is a short ack — that's fine, it isn't
  measured (it writes to the default artifact dir, not `benchmarks_current_run/`, so the report
  excludes it).

---

## The core invariant

Prefix-aware routing can only *win* when the reusable working set brackets the KV pool:

```
per_replica_KV_tokens   <   Σ(distinct reusable prefix tokens)   <   pool_KV_tokens
```

- **Below the floor** → the working set fits in one replica → every router ties (no signal).
- **In-band** → scatter routing thrashes (each replica tries to hold everything → eviction);
  prefix-aware routing pins each context to a home replica (each holds ~1/N → high hit rate, low
  TTFT). **That gap is the entire effect size.**
- **Above the ceiling** → nothing fits anywhere → you're measuring eviction, not routing.

The **fingerprint window** ties into this: the gateway keys the **leading 2048 chars** of a message
(`FINGERPRINT_CHARS`). Every shared context must fill that window (with margin) so its leading
2048 chars are 100% shared document and it keys to a single home. The generator enforces this — the
smallest `--buckets` size must exceed ~2560 chars (≈434 tok at 5.9 chars/tok), else it errors.

### Portability across TP/DP

The band is per-**gateway** (`per_replica × endpoints_in_that_gateway`), not per-box; you saturate
8 GPUs by tiling identical gateways. WS 1.19M keeps chat-master in-band across the 8-GPU-saturating
routing domains — TP2×DP4, TP2×DP2, TP1×DP8, and TP1×DP4 (the binding ceiling at 1.48M) — and it
doubles as the vLLM-baseline / internal-APC reference for single-endpoint deployments. **Changing
TP or KV dtype shifts the band → regenerate** (`--per-replica-tokens` × `--replicas`), and re-measure
`num_gpu_blocks × 32` on your deployment before a timed run.

---

## Full parameter reference

Run `python3 gen_rag_kv_dataset.py --help` for the authoritative list. Grouped by role:

**Fleet / band (sets the floor and ceiling):**
- `--per-replica-tokens` — reusable KV tokens one replica holds = `num_gpu_blocks × block_size`
  (measure via `vllm:cache_config_info`). The band **floor**.
- `--replicas` — replicas one gateway routes across (DP degree / endpoints). `pool = per_replica ×
  replicas` is the band **ceiling**.
- `--block-size` — vLLM KV block size (32). Prefixes are block-aligned; physical reuse = `S // 32`.

**Working set (where you sit in the band):**
- `--target-ws-tokens` — explicit reusable working set in tokens (what chat-master uses).
- `--ws-multiplier` — alternative: WS as a multiple of per-replica (used by chatbot-sweet). Ignored
  if `--target-ws-tokens` is set.
- `--buckets` — `len:weight,…` distribution of **shared-prefix (context) lengths** in tokens
  (block-aligned). Their sum reaches the working set; the count of draws = number of distinct
  contexts. Every size must exceed the fingerprint window.

**Intra-prompt split (shared vs recomputed tail — pick one):**
- `--shared-frac F` — **fixed split, total floats.** tail sized so `shared/(shared+tail)=F`.
- `--target-prompt-tokens T` — **fixed total, split varies.** tail = `T − shared`; every prompt is
  `T` tokens, split = `shared/T` varies between prefixes. Overrides `--shared-frac`. (chat-master.)
- `--question-tokens` — legacy fixed tail size, used only when both of the above are unset
  (RAG-style tiny question after a big shared doc).
- `--chars-per-token` — char↔token ratio for rendering text to a target token length (sizing aid;
  final ISL is calibrated against the real tokenizer via `--target-prompt-tokens`).

**Traffic distribution (inter-prompt):**
- `--n-prompts` — total measured prompts.
- `--unique-frac` — fraction that are truly one-shot (cold-miss floor).
- `--min-repeats` — guaranteed reuses per distinct prefix (keeps the whole set hot under skew).
- `--dist {zipf,uniform}` / `--zipf-s` — popularity law over the prefix pool. `uniform` = clean
  capacity probe; `zipf` = realistic hot tail.

**Bookkeeping:**
- `--seed` — fixes all randomness (byte-identical output).
- `--profile` — label recorded in the manifest.
- `--out` — output `.jsonl` path (`.warmup.jsonl` + `.manifest.json` derived from it).
- `--emit-warmup` / `--no-emit-warmup` — write the first-touch warmup file (on by default).
- `--cip-src` / `$CIP_SRC` — optional CIP src tree for the real gateway-fingerprint self-check
  (best effort; skipped harmlessly if unset/missing).

---

## chatbot-sweet — 8×H100 reference (kept, not default)

`make_chatbot.sh` targets the older fleet: **8×H100 80GB, 2× vLLM (TP4/DP1) behind haproxy**
(leastconn) on `:8000`. It uses the **fixed-split** mode (`--shared-frac 0.7`) with a broader
prefix-length mix (768/1024/1536), sized via `--ws-multiplier 1.3` to ~1.25M (0.65× the 1.92M pool,
low in-band for headroom). Realized: 1126 distinct prefixes, ISL ~1525 tok/req, 70/30 split. Kept
for reference; use it explicitly:

```bash
cd ../aiperf-cw
CUSTOM_DATASET=../custom-datasets/datasets/chatbot-sweet-8xh100-2xtp4.jsonl ./run_aiperf-report.sh
```

---

## Running it

The runner `../aiperf-cw/run_aiperf-report.sh` has a single toggle; everything else (fleet, gateway,
concurrency schedule, durations) stays fixed, so **the dataset is the only variable** across the
4-arm matrix (vLLM baseline / CIP passthrough / CIP+CogniKV+KV-routing / CIP all-on).

```bash
cd ../aiperf-cw
./run_aiperf-report.sh                    # USE_CUSTOM_DATASET=1, default = chat-master-8xh200

USE_CUSTOM_DATASET=0 ./run_aiperf-report.sh   # original synthetic ISL/OSL behavior
```

- `USE_CUSTOM_DATASET=1` (default) → the **warmup leg** serves `<name>.warmup.jsonl` and the
  **measured loop** serves `<name>.jsonl`. `CUSTOM_DATASET` defaults to `chat-master-8xh200.jsonl`,
  resolved relative to the runner; `CUSTOM_WARMUP` is auto-derived. Override `CUSTOM_DATASET` to pin
  a different file.
- Run the **identical** command for all 4 arms — same dataset, so any delta is routing / CogniKV.

## Determinism

Every random draw goes through a **seeded** `random.Random(seed + offset)`; there is no wall-clock
or unseeded randomness, and files are written with a fixed newline. Fixed `--seed` ⇒ byte-identical
`.jsonl` / `.warmup.jsonl` / `.manifest.json`. That's why git can ignore the data and trust the
recipes to reproduce it exactly.
