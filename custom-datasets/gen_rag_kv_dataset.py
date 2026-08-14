#!/usr/bin/env python3
# Copyright (c) 2026 CogniwareAI.
"""Generate a config-aware, RAG-like, KV-clustered load-test dataset (AIPerf single_turn).

Purpose
-------
Produce ONE "sweet-spot" dataset that proves KV reuse / KV-aware routing works on a specific
fleet. The core invariant every knob serves:

    per_replica_KV_tokens  <  (distinct reusable prefix tokens)  <  pool_KV_tokens

Below the floor the working set fits in one replica and every router ties (no signal). Above the
ceiling nothing fits and you are testing eviction, not routing. In between, prefix-aware routing
pins each recurring document to a home replica (high prefix-cache hit rate, low TTFT) while
scatter routing thrashes. That gap is the entire effect size.

Fleet defaults are MEASURED on 8xH200 Llama-3.3-70B, bf16 weights + fp8 KV, 1 vLLM TP2xDP4:
`vllm:cache_config_info` reported num_gpu_blocks=30023, block_size=32  -> ~960k tokens/replica,
4 replicas -> ~3.84M-token pool. Override --per-replica-tokens / --replicas for any other split
of the same 8 GPUs (see README "Portability across TP/DP").

Output
------
  <out>.jsonl        AIPerf custom input: one {"text": ...} object per line (single_turn).
  <out>.manifest.json  Realized distribution + working-set-vs-pool audit so the regime is visible.

Determinism: fixed --seed => byte-identical files. No wall-clock, no unseeded randomness.

Wiring into cw-eval/aiperf-cw/run_aiperf-report.sh: drop the --synthetic-input-tokens-* flags and
add  --input-file <out>.jsonl  --custom-dataset-type single_turn  (see README).
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

# ─────────────────────────────────────────────────────────────────────────────────────────────
# Deterministic synthetic RAG content banks (no external corpus dependency; swap for SCBench
# content later without touching the sizing/distribution machinery below).
# ─────────────────────────────────────────────────────────────────────────────────────────────
_DOMAINS = [
    "distributed systems", "renewable energy grids", "clinical trial design",
    "maritime logistics", "quantum error correction", "municipal water treatment",
    "aviation safety", "agricultural genomics", "seismic risk modelling",
    "semiconductor lithography", "public-health surveillance", "cryptographic protocols",
    "satellite constellation ops", "battery thermal management", "wildfire prediction",
    "high-frequency trading risk",
]
_ADJ = ["adaptive", "resilient", "bounded", "hierarchical", "federated", "adversarial",
        "idempotent", "deterministic", "asynchronous", "fault-tolerant", "elastic", "isolated",
        "observable", "quantized", "speculative", "coalesced"]
_NOUN = ["throughput", "latency budget", "failure domain", "consistency model", "retry storm",
         "back-pressure", "checkpoint", "quorum", "eviction policy", "saturation point",
         "control plane", "telemetry pipeline", "admission gate", "replica set", "cache tier",
         "isolation boundary"]
_VERB = ["degrades", "amortizes", "propagates", "bounds", "reconciles", "throttles",
         "partitions", "replicates", "invalidates", "coalesces", "serializes", "preempts"]


def _sentence(rng: random.Random) -> str:
    a, n, v, n2 = rng.choice(_ADJ), rng.choice(_NOUN), rng.choice(_VERB), rng.choice(_NOUN)
    d = rng.choice(_DOMAINS)
    return (f"In {d}, the {a} {n} {v} the {rng.choice(_ADJ)} {n2} whenever the workload "
            f"crosses its {rng.choice(_ADJ)} threshold, so operators must reason about the "
            f"{rng.choice(_NOUN)} before the {rng.choice(_NOUN)} is exhausted.")


def _trim(text: str, target_chars: int) -> str:
    """Trim to ~target_chars at a word boundary (keeps rendered length close to intent, so the
    working set / intra-prompt split track the requested numbers instead of overshooting by a
    whole paragraph -- which matters a lot for short chatbot prefixes)."""
    if len(text) <= target_chars:
        return text
    cut = text.rfind(" ", 0, target_chars)
    return text[: cut if cut > 0 else target_chars].rstrip() + "."


def _body(rng: random.Random, target_chars: int, header: str) -> str:
    """Deterministic body of ~target_chars, starting with a unique header (well inside the
    leading 2048 chars the gateway fingerprints, so each doc keys to a distinct home). The header
    is never trimmed (it is far shorter than target and carries the fingerprint identity)."""
    parts = [header]
    total = len(header)
    while total < target_chars:
        p = " ".join(_sentence(rng) for _ in range(rng.randint(4, 7)))
        parts.append(p)
        total += len(p) + 2
    return _trim("\n\n".join(parts), target_chars)


# Follow-up user turns for the chatbot intra-prompt tail. The tail is the UNIQUE part of each
# prompt (the "latest user message"); the shared context/history sits before it. It must land
# AFTER the fingerprint window (>2048 chars into the prompt) so it never perturbs routing, and
# it must vary per occurrence so prompts are not byte-identical (only the shared S//32 blocks reuse).
_USER_TURNS = [
    "Thanks, that helps. Following up on that,",
    "Got it. One more thing about my situation:",
    "Okay, but in my specific case,",
    "That makes sense. Can you also clarify",
    "Appreciate it. Now, regarding the earlier point,",
    "Understood. To confirm my understanding,",
    "Right, here is where I am still stuck:",
    "Perfect. Switching gears slightly,",
    "Hmm, that raises another question for me.",
    "Noted. Let me give you a bit more detail:",
]


def _tail(rng: random.Random, target_chars: int, opener: str) -> str:
    """Deterministic unique 'latest user turn' of ~target_chars, starting with `opener`.
    One sentence per step (keeps overshoot < one sentence so the realized intra-prompt split
    tracks --shared-frac closely). Uses the same sentence bank as the body."""
    parts = [opener]
    total = len(opener)
    while total < target_chars:
        p = _sentence(rng)
        parts.append(p)
        total += len(p) + 1
    return _trim(" ".join(parts), target_chars)


def _tail_tokens(shared_tok: int, args) -> int:
    """Tokens for the unique tail. Priority:
      1. --target-prompt-tokens T: size the tail as T - shared so the TOTAL prompt is fixed at T.
         The intra-prompt split (shared/T) then VARIES across prefixes of different shared length
         -- one frozen ISL, a distribution of splits.
      2. --shared-frac F: size the tail so shared/(shared+tail)=F (fixed split, total floats).
      3. neither: legacy fixed --question-tokens tail (RAG-style tiny question)."""
    if getattr(args, "target_prompt_tokens", None):
        return max(1, int(args.target_prompt_tokens) - int(round(shared_tok)))
    if args.shared_frac is not None:
        f = min(max(args.shared_frac, 0.01), 0.999)
        return max(1, round(shared_tok * (1.0 - f) / f))
    return args.question_tokens


# ─────────────────────────────────────────────────────────────────────────────────────────────
# Sizing
# ─────────────────────────────────────────────────────────────────────────────────────────────
# The gateway fingerprints the leading N chars of a single-turn message
# (api_gateway/prefix_hashing.py::_SINGLE_TURN_PREFIX_CHARS). The SHARED document must fill this
# window entirely, with margin, or the varying question tail leaks into the fingerprint and each
# occurrence keys distinctly -> clustering shatters. Every doc's char length must exceed this.
FINGERPRINT_CHARS = 2048
FINGERPRINT_MARGIN_CHARS = 512


def _align(tokens: int, block: int) -> int:
    """Round up to a whole KV block so 'working set in tokens' == 'blocks * block_size'."""
    return ((tokens + block - 1) // block) * block


def draw_prefix_lengths(target_ws_tokens: int, buckets: list[tuple[int, float]],
                        block: int, seed: int) -> list[int]:
    """Draw block-aligned doc lengths (tokens) until their sum reaches the target working set.
    Returns the list of distinct-prefix lengths (its length == number of distinct prefixes)."""
    rng = random.Random(seed)
    sizes = [s for s, _ in buckets]
    weights = [w for _, w in buckets]
    lengths: list[int] = []
    total = 0
    while total < target_ws_tokens:
        L = _align(rng.choices(sizes, weights=weights, k=1)[0], block)
        lengths.append(L)
        total += L
    return lengths


def zipf_extra_counts(n: int, budget: int, s: float, uniform: bool, seed: int) -> list[int]:
    """Allocate `budget` extra occurrences across n prefixes by a Zipf(s) popularity law
    (or uniform). Deterministic: largest-remainder apportionment, no sampling variance.
    Popularity rank is decorrelated from doc length via a seeded shuffle."""
    if n == 0 or budget <= 0:
        return [0] * n
    order = list(range(n))
    random.Random(seed).shuffle(order)  # which prefix becomes the hot one is seed-fixed
    if uniform:
        weights = [1.0] * n
    else:
        weights = [0.0] * n
        for rank, idx in enumerate(order, start=1):
            weights[idx] = 1.0 / (rank ** s)
    tot = sum(weights)
    raw = [budget * w / tot for w in weights]
    counts = [int(x) for x in raw]
    rem = budget - sum(counts)
    # hand out the remaining units to the largest fractional parts (stable, deterministic)
    frac = sorted(range(n), key=lambda i: (raw[i] - counts[i], -i), reverse=True)
    for i in frac[:rem]:
        counts[i] += 1
    return counts


def space_out(occurrences: list[tuple[str, int]]) -> list[str]:
    """Order a multiset of prefix-occurrences so no key repeats back-to-back and hot keys are
    maximally spaced (classic max-heap reorganization). Deterministic tie-break by key.

    occurrences: list of (key, count). Unique one-shot prompts arrive as count-1 keys and thus
    scatter naturally through the timeline."""
    heap = [(-c, k) for k, c in occurrences if c > 0]
    heapq.heapify(heap)
    out: list[str] = []
    prev: str | None = None
    while heap:
        top = heapq.heappop(heap)
        if top[1] == prev and heap:
            nxt = heapq.heappop(heap)
            heapq.heappush(heap, top)
            top = nxt
        cnt, key = -top[0], top[1]
        out.append(key)
        prev = key
        if cnt - 1 > 0:
            heapq.heappush(heap, (-(cnt - 1), key))
    return out


# ─────────────────────────────────────────────────────────────────────────────────────────────
# Build
# ─────────────────────────────────────────────────────────────────────────────────────────────
def build(args) -> tuple[list[dict], dict]:
    cpt = args.chars_per_token
    q_chars = int(args.question_tokens * cpt)
    # chatbot-style varying tail whenever the split is driven (fixed-split OR fixed-total mode);
    # only the legacy RAG path (both unset) uses the fixed canned question.
    use_chatbot_tail = args.shared_frac is not None or args.target_prompt_tokens is not None

    # 1) distinct reusable prefixes (RAG documents), sized to the target working set.
    lengths = draw_prefix_lengths(args.target_ws_tokens, args.buckets, args.block_size, args.seed)
    n_distinct = len(lengths)
    docs: list[str] = []
    for d, L in enumerate(lengths):
        domain = _DOMAINS[d % len(_DOMAINS)]
        header = (f"TECHNICAL REFERENCE DOCUMENT {d:04d} - {domain.upper()} "
                  f"(revision {d * 7 + 3}.{d % 5})\n"
                  f"Document identifier: DOC-{d:04d}-{domain.replace(' ', '-')}\n"
                  f"This reference specifies the operational envelope, invariants, and failure "
                  f"semantics for {domain} as deployed in production.")
        body = _body(random.Random(args.seed + 1000 + d), target_chars=int(L * cpt), header=header)
        docs.append(body)

    # 2) occurrence budget: split total prompts into reuse (prefix-heavy) vs unique one-shot.
    n_unique = int(round(args.n_prompts * args.unique_frac))
    n_reuse = args.n_prompts - n_unique
    floor = args.min_repeats * n_distinct
    if n_reuse < floor:
        raise SystemExit(
            f"ERROR: reuse budget {n_reuse} < min-repeats floor {floor} "
            f"({args.min_repeats} x {n_distinct} distinct). Raise --n-prompts, lower "
            f"--unique-frac/--min-repeats, or reduce the working set.")
    extra = zipf_extra_counts(n_distinct, n_reuse - floor, args.zipf_s,
                              args.dist == "uniform", args.seed + 7)
    occ_counts = [args.min_repeats + e for e in extra]      # every prefix reused >= min_repeats

    # 3) build the ordered occurrence stream (prefix keys + unique keys), well spaced.
    occ = [(f"P{d}", occ_counts[d]) for d in range(n_distinct)]
    occ += [(f"U{j}", 1) for j in range(n_unique)]
    order = space_out(occ)

    # 4) render each occurrence to a {"text"} row. Shared prefix first (identical leading 2048
    #    chars => shared fingerprint => routes to one home + reuses S//32 KV blocks) + a UNIQUE
    #    per-occurrence tail (the "latest user turn"; varies so prompts are not byte-identical
    #    and the tail is recomputed, never reused).
    uL = _align(args.buckets[len(args.buckets) // 2][0], args.block_size)  # unique one-shot length
    shared_seen: list[int] = []
    tail_seen: list[int] = []
    q_seen: dict[str, int] = {}
    rows: list[dict] = []
    for key in order:
        q = q_seen.get(key, 0)
        q_seen[key] = q + 1
        if key.startswith("P"):
            d = int(key[1:])
            doc = docs[d]
            shared_tok = len(doc) / cpt          # actual rendered shared length
            tail_tok = _tail_tokens(round(shared_tok), args)
            trng = random.Random(args.seed + 900000 + d * 4096 + q)
            if use_chatbot_tail:
                opener = (f"\n\n[user turn {q + 1}] " + trng.choice(_USER_TURNS) +
                          f" (re DOC-{d:04d}, query {q + 1})")
                tail = "\n\n" + _tail(trng, int(tail_tok * cpt), opener)
            else:
                tail = (f"\n\nUsing ONLY the reference document above, answer this specific "
                        f"question (query {q + 1}): What operational threshold does the section "
                        f"on point {q + 1} of DOC-{d:04d} describe, and what happens when it is "
                        f"crossed? Answer concisely.")
        else:
            j = int(key[1:])
            domain = _DOMAINS[(j * 3 + 1) % len(_DOMAINS)]
            header = (f"ONE-SHOT MEMO {j:05d} - {domain.upper()} (ref {j * 13 + 1})\n"
                      f"Memo identifier: MEMO-{j:05d}-{domain.replace(' ', '-')}\n"
                      f"Single-use operational note for {domain}; not reused elsewhere.")
            # unique docs get a mid-bucket length so they add realistic cold-miss pressure.
            doc = _body(random.Random(args.seed + 500000 + j), target_chars=int(uL * cpt),
                        header=header)
            shared_tok = len(doc) / cpt          # actual rendered shared length
            tail_tok = _tail_tokens(round(shared_tok), args)
            trng = random.Random(args.seed + 700000 + j)
            if use_chatbot_tail:
                opener = (f"\n\n[user turn 1] " + trng.choice(_USER_TURNS) +
                          f" (re MEMO-{j:05d})")
                tail = "\n\n" + _tail(trng, int(tail_tok * cpt), opener)
            else:
                tail = ("\n\nUsing ONLY the memo above, answer concisely: what single mitigation "
                        "does it prescribe?")
        # legacy RAG mode: pad the fixed question to ~--question-tokens without touching the prefix
        if not use_chatbot_tail and len(tail) < q_chars:
            tail = tail + " Provide the reasoning in one short paragraph." * (
                1 + (q_chars - len(tail)) // 48)
        shared_seen.append(shared_tok)
        tail_seen.append(len(tail) / cpt)
        rows.append({"text": doc + tail})

    # 5) audit / manifest
    per_replica = args.per_replica_tokens
    pool = per_replica * args.replicas
    nominal_ws = sum(lengths)
    reused_ws = sum(lengths)  # every distinct prefix is reused (min_repeats>=2) -> full set is hot
    in_band = per_replica < nominal_ws < pool
    hist = sorted(occ_counts)
    avg_shared = sum(shared_seen) / len(shared_seen)
    avg_tail = sum(tail_seen) / len(tail_seen)
    per_split = [s / (s + t) for s, t in zip(shared_seen, tail_seen)]
    realized_shared_frac = sum(per_split) / len(per_split)
    manifest = {
        "seed": args.seed,
        "profile": args.profile,
        "fleet": {
            "per_replica_tokens": per_replica, "replicas": args.replicas,
            "pool_tokens": pool, "block_size": args.block_size,
            "chars_per_token": cpt,
        },
        "regime": {
            "name": "sweet-spot",
            "target_ws_tokens": args.target_ws_tokens,
            "nominal_working_set_tokens": nominal_ws,
            "reused_working_set_tokens": reused_ws,
            "floor_per_replica_tokens": per_replica,
            "ceiling_pool_tokens": pool,
            "ws_over_replica": round(nominal_ws / per_replica, 3),
            "ws_over_pool": round(nominal_ws / pool, 3),
            "in_band": in_band,
        },
        "prefixes": {
            "distinct": n_distinct,
            "length_tokens_min": min(lengths), "length_tokens_max": max(lengths),
            "length_tokens_avg": round(nominal_ws / n_distinct, 1),
        },
        "intra_prompt": {
            "mode": ("fixed-total" if args.target_prompt_tokens
                     else "fixed-split" if args.shared_frac is not None else "legacy-rag"),
            "target_prompt_tokens": args.target_prompt_tokens,
            "shared_frac_target": args.shared_frac,
            "shared_frac_realized": round(realized_shared_frac, 3),
            "shared_frac_realized_min": round(min(per_split), 3),
            "shared_frac_realized_max": round(max(per_split), 3),
            "shared_tokens_avg": round(avg_shared, 1),
            "tail_tokens_avg": round(avg_tail, 1),
            "prompt_tokens_avg": round(avg_shared + avg_tail, 1),
        },
        "prompts": {
            "total": len(rows), "reuse": n_reuse, "unique_oneshot": n_unique,
            "unique_frac": args.unique_frac, "min_repeats": args.min_repeats,
            "distribution": args.dist, "zipf_s": args.zipf_s,
            "repeats_min": hist[0], "repeats_median": hist[len(hist) // 2],
            "repeats_max": hist[-1],
        },
    }

    # 6) warmup rows: exactly one first-touch per distinct prefix. Same shared doc => identical
    #    leading 2048 chars => identical fingerprint => warms the SAME home replica and the SAME
    #    S//32 KV blocks the measured legs will reuse. No one-shots, no Zipf: every prefix once.
    warmup_rows: list[dict] = []
    for d, doc in enumerate(docs):
        warmup_rows.append({"text": doc + (
            f"\n\n[warmup first-touch DOC-{d:04d}] Acknowledge the context above in one short "
            f"sentence so its shared prefix becomes resident in the KV cache.")})

    return rows, manifest, warmup_rows


# ─────────────────────────────────────────────────────────────────────────────────────────────
# Validation: recompute the gateway fingerprint and confirm the clustering is real.
# ─────────────────────────────────────────────────────────────────────────────────────────────
def validate_fingerprints(rows: list[dict], cip_src: Path | None) -> int:
    if not cip_src or not Path(cip_src).exists():
        print("  (skipped fingerprint validation: no --cip-src / $CIP_SRC set)")
        return -1
    try:
        sys.path.insert(0, str(cip_src))
        from cogniware.platform.api_gateway.prefix_hashing import compute_prefix_context
    except Exception as exc:  # optional aid only
        print(f"  (skipped fingerprint validation: {exc})")
        return -1
    seen: set[str] = set()
    for r in rows:
        body = SimpleNamespace(messages=[SimpleNamespace(role="user", content=r["text"])],
                               tools=None)
        ctx = compute_prefix_context(body)
        seen.add(ctx.chat_history_prefix_hash or "")
    return len(seen)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # Fleet (MEASURED defaults: 8xH200 Llama-3.3-70B bf16 + fp8 KV, 1 vLLM TP2xDP4).
    ap.add_argument("--per-replica-tokens", type=int, default=960_000,
                    help="Reusable KV tokens per replica = num_gpu_blocks * block_size. "
                         "MEASURE on your fleet (vllm:cache_config_info / startup log).")
    ap.add_argument("--replicas", type=int, default=4, help="Addressable replicas (DP degree).")
    ap.add_argument("--block-size", type=int, default=32)
    ap.add_argument("--chars-per-token", type=float, default=4.0)
    # Regime: sweet-spot working set = multiplier x per-replica (must stay < pool).
    ap.add_argument("--ws-multiplier", type=float, default=2.0,
                    help="Target working set as a multiple of per-replica KV (2.0 => squarely "
                         "in-band on TP2xDP4). Ignored if --target-ws-tokens is given.")
    ap.add_argument("--target-ws-tokens", type=int, default=None,
                    help="Explicit target working-set tokens (overrides --ws-multiplier).")
    # RAG document length mix (block-aligned tokens : weight).
    ap.add_argument("--buckets", default="2048:0.4,4096:0.4,8192:0.2",
                    help="Comma list of shared_prefix_len_tokens:weight. These are the REUSABLE "
                         "shared prefixes (RAG docs / chat histories). Their sum == working set. "
                         "Every bucket must exceed the fingerprint window (>=640 tok).")
    ap.add_argument("--question-tokens", type=int, default=48,
                    help="Legacy fixed tail size (tokens), used only when --shared-frac is unset "
                         "(RAG: tiny question after a big shared doc).")
    ap.add_argument("--shared-frac", type=float, default=None,
                    help="Intra-prompt split: fraction of each prompt that is the SHARED prefix "
                         "(the rest is a unique per-occurrence tail). 0.7 => 70%% shared / 30%% "
                         "unique tail (chatbot / multi-turn). Unset => legacy RAG (~97-99%% shared "
                         "via fixed --question-tokens). Drives physical KV block reuse (S//32 "
                         "blocks reused, tail recomputed). Fixed split => total prompt length floats.")
    ap.add_argument("--target-prompt-tokens", type=int, default=None,
                    help="FIX the total prompt length (shared prefix + unique tail) to this many "
                         "tokens: tail = target - shared, per prefix. With a multi-value --buckets "
                         "(varying shared-prefix lengths) this yields ONE frozen ISL with a "
                         "DISTRIBUTION of intra-prompt splits (split = shared/target). Overrides "
                         "--shared-frac. Every distinct prefix keeps a constant length across reuses "
                         "(so KV/prefix reuse is preserved); the split varies BETWEEN prefixes.")
    ap.add_argument("--profile", default="custom",
                    help="Label recorded in the manifest (e.g. rag, chatbot).")
    ap.add_argument("--emit-warmup", dest="emit_warmup", action="store_true", default=True,
                    help="Also write <out>.warmup.jsonl: one first-touch per distinct prefix "
                         "(same shared docs => identical fingerprints) to pre-warm KV before the "
                         "measured legs. On by default.")
    ap.add_argument("--no-emit-warmup", dest="emit_warmup", action="store_false")
    # Traffic distribution.
    ap.add_argument("--n-prompts", type=int, default=12_000)
    ap.add_argument("--unique-frac", type=float, default=0.2,
                    help="Fraction of prompts that are truly one-shot (cold-miss floor).")
    ap.add_argument("--min-repeats", type=int, default=3,
                    help="Guaranteed reuses per distinct prefix (keeps the whole working set hot "
                         "even under Zipf skew).")
    ap.add_argument("--dist", choices=["zipf", "uniform"], default="zipf")
    ap.add_argument("--zipf-s", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=20260717)
    ap.add_argument("--out", type=Path, default=Path("datasets/chat-master-8xh200.jsonl"))
    ap.add_argument("--cip-src", type=Path,
                    default=(Path(os.environ["CIP_SRC"]) if os.environ.get("CIP_SRC") else None),
                    help="CIP src tree for the real gateway fingerprint self-check (best effort). "
                         "Set --cip-src or $CIP_SRC to enable; skipped (harmless) if unset/missing.")
    args = ap.parse_args()

    args.buckets = [(int(s.split(":")[0]), float(s.split(":")[1])) for s in args.buckets.split(",")]
    if args.target_ws_tokens is None:
        args.target_ws_tokens = int(args.per_replica_tokens * args.ws_multiplier)

    # Guard the fingerprint invariant: the smallest doc must overflow the fingerprint window so the
    # leading FINGERPRINT_CHARS are 100% shared document (never the varying question tail).
    min_doc_chars = min(s for s, _ in args.buckets) * args.chars_per_token
    need_chars = FINGERPRINT_CHARS + FINGERPRINT_MARGIN_CHARS
    if min_doc_chars < need_chars:
        min_tok = int(-(-need_chars // args.chars_per_token))  # ceil
        raise SystemExit(
            f"ERROR: smallest --buckets doc is {int(min_doc_chars)} chars, below the "
            f"{need_chars}-char fingerprint window (gateway keys the leading {FINGERPRINT_CHARS} "
            f"chars). The question tail would leak into the fingerprint and clustering would "
            f"shatter. Use doc lengths >= {min_tok} tokens (at {args.chars_per_token} chars/tok).")

    # Fixed-total mode: the target prompt length must exceed the largest (block-aligned) prefix so
    # every prefix leaves a positive unique tail; else the split would be >=100% shared for some.
    if args.target_prompt_tokens is not None:
        max_prefix = max(_align(s, args.block_size) for s, _ in args.buckets)
        if args.target_prompt_tokens <= max_prefix:
            raise SystemExit(
                f"ERROR: --target-prompt-tokens {args.target_prompt_tokens} must exceed the largest "
                f"--buckets prefix ({max_prefix} tok, block-aligned) so the tail is positive. "
                f"Raise --target-prompt-tokens or lower the top --buckets size.")

    pool = args.per_replica_tokens * args.replicas
    if not (args.per_replica_tokens < args.target_ws_tokens < pool):
        print(f"WARNING: target working set {args.target_ws_tokens:,} is NOT in-band "
              f"(per-replica {args.per_replica_tokens:,} < WS < pool {pool:,}). "
              f"This will not be a sweet-spot dataset for this fleet.", file=sys.stderr)

    rows, manifest, warmup_rows = build(args)

    distinct = validate_fingerprints(rows, args.cip_src)
    expected = manifest["prefixes"]["distinct"] + manifest["prompts"]["unique_oneshot"]
    if distinct not in (expected, -1):
        print(f"ERROR: distinct fingerprints {distinct} != expected {expected} -- clustering is "
              f"wrong (check the leading 2048 chars are fully shared).", file=sys.stderr)
        return 1
    manifest["validation"] = {"distinct_fingerprints": distinct, "expected": expected,
                              "status": "OK" if distinct in (expected, -1) else "MISMATCH"}

    _write_jsonl(args.out, rows)
    mpath = args.out.with_suffix(".manifest.json")
    wpath = args.out.with_suffix(".warmup.jsonl")
    if args.emit_warmup:
        _write_jsonl(wpath, warmup_rows)
        manifest["warmup"] = {"file": wpath.name, "prompts": len(warmup_rows),
                              "note": "one first-touch per distinct prefix; run before measured legs"}
    mpath.write_text(json.dumps(manifest, indent=2))

    r = manifest["regime"]
    avg_chars = sum(len(x["text"]) for x in rows) // max(1, len(rows))
    print(f"Wrote {len(rows)} prompts -> {args.out}")
    print(f"  distinct prefixes : {manifest['prefixes']['distinct']} "
          f"(lens {manifest['prefixes']['length_tokens_min']}-"
          f"{manifest['prefixes']['length_tokens_max']} tok, avg "
          f"{manifest['prefixes']['length_tokens_avg']})")
    print(f"  working set       : {r['nominal_working_set_tokens']:,} tok  "
          f"= {r['ws_over_replica']}x per-replica, {r['ws_over_pool']}x pool  "
          f"[{'IN-BAND' if r['in_band'] else 'OUT-OF-BAND'}]")
    ip = manifest["intra_prompt"]
    print(f"  intra-prompt split: shared {ip['shared_frac_realized']} "
          f"(target {ip['shared_frac_target']})  shared~{ip['shared_tokens_avg']:.0f} tok / "
          f"tail~{ip['tail_tokens_avg']:.0f} tok  => prompt~{ip['prompt_tokens_avg']:.0f} tok")
    print(f"  reuse/unique      : {manifest['prompts']['reuse']}/"
          f"{manifest['prompts']['unique_oneshot']}  "
          f"repeats {manifest['prompts']['repeats_min']}/"
          f"{manifest['prompts']['repeats_median']}/{manifest['prompts']['repeats_max']} "
          f"(min/med/max), dist={args.dist}")
    print(f"  avg prompt chars  : ~{avg_chars}  (~{avg_chars // int(args.chars_per_token)} tok)")
    print(f"  fingerprint check : {manifest['validation']['status']} "
          f"({distinct} distinct)" if distinct != -1 else "  fingerprint check : skipped")
    print(f"  manifest          : {mpath}")
    if args.emit_warmup:
        print(f"  warmup            : {wpath}  ({len(warmup_rows)} first-touch prompts, "
              f"1 per distinct prefix)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
