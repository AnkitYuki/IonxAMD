#!/usr/bin/env python3
"""Generate a SHORT-ISL / LONG-OSL (decode-heavy) load-test dataset.

Counterpart to gen_rag_kv_dataset.py. That generator builds long, cacheable shared prefixes and is
structurally unable to emit short prompts (it enforces a 2560-char floor per prompt so the gateway's
leading-2048-char fingerprint is fully inside the shared document). This generator does the opposite:
every prompt is a short, unique instruction of an EXACT token length, phrased to elicit a long
free-form answer.

ISL is exact, not estimated. Prompts are fitted to their target token count with the real tokenizer
in the loop: each candidate addition is re-encoded and the row is only emitted once
len(encode(text, add_special_tokens=False)) == target. There is no chars-per-token model here.

Fitting procedure per row:
  head   = "<opener> how the <adj> <noun> <verb> the <adj> <noun> in <domain>."
  aspects= " Cover <item>, <item>, ..."            <- grown to fill the budget
  tail   = " Respond in at least <W> words ..."    <- the length mandate, always last
Coarse fill adds aspect items (>=2 tokens each, comma included) while >=2 tokens remain, then a
single 1-token adjective is inserted if exactly 1 token remains. Every addition is verified by
re-encoding, so the emitted length is exact by construction, not by calibration.

OSL is NOT controlled by this file. The prompts REQUEST >= --target-words words; whether a given
serving stack honours that depends on the sampling parameters. run_aiperf-report.sh pins output
length with max_tokens/min_tokens/ignore_eos, which overrides the prompt entirely.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────────────────────
# Vocabulary. Shared shape with gen_rag_kv_dataset.py so both datasets read as one family.
# ─────────────────────────────────────────────────────────────────────────────────────────────
_OPENERS = [
    "Write a detailed technical explanation of",
    "Explain in depth",
    "Produce a thorough walkthrough of",
    "Write a comprehensive analysis of",
    "Give a complete, in-depth account of",
    "Write an extended technical brief on",
    "Lay out a detailed engineering explanation of",
    "Write a thorough design discussion of",
    "Describe at length",
    "Work through, in full detail,",
]

_DOMAINS = ["inference serving", "KV cache management", "request routing", "batch scheduling",
            "model parallelism", "capacity planning", "autoscaling", "observability",
            "load balancing", "storage tiering", "admission control", "failure recovery",
            "cluster scheduling", "network fabric design"]

_ADJ = ["contended", "saturated", "partitioned", "replicated", "quantized", "pipelined",
        "colocated", "throttled", "degraded", "oversubscribed", "sharded", "preemptible"]

_NOUN = ["scheduler", "cache tier", "admission gate", "replica set", "control plane",
         "telemetry pipeline", "isolation boundary", "block allocator", "routing table",
         "eviction policy", "queue depth", "prefill stage", "decode loop", "token budget"]

_VERB = ["degrades", "amortizes", "propagates", "bounds", "reconciles", "throttles",
         "partitions", "invalidates", "coalesces", "serializes", "preempts", "starves"]

# Aspect list items. Single-word entries cost 2 tokens with their leading comma; multi-word entries
# cost 3-5. The pool must retain cost-2 entries so any remaining budget >=2 is always fillable.
_ASPECTS = ["latency", "throughput", "eviction", "fairness", "recovery", "saturation",
            "queueing", "retries", "batching", "scheduling", "prefetching", "invalidation",
            "replication", "sharding", "quantization", "checkpointing", "fragmentation",
            "tail latency", "admission control", "backpressure limits", "cache residency",
            "block reuse", "memory pressure", "request fan-out", "replica affinity",
            "warmup behaviour", "failure semantics", "capacity headroom", "cold-start cost",
            "steady-state throughput", "eviction ordering", "queue fairness"]

# Exactly-one-token adjectives, used only for the final +1 adjustment.
_ADJ_1TOK = ["hot", "cold", "small", "large", "fast", "slow", "shared", "local", "warm",
             "tight", "strict", "deep", "flat", "thin"]


def _head(rng: random.Random) -> str:
    return (f"{rng.choice(_OPENERS)} how the {rng.choice(_ADJ)} {rng.choice(_NOUN)} "
            f"{rng.choice(_VERB)} the {rng.choice(_ADJ)} {rng.choice(_NOUN)} "
            f"in {rng.choice(_DOMAINS)}.")


def _tail(words: int) -> str:
    return (f" Respond in at least {words} words of continuous prose, with concrete examples, "
            f"explicit trade-offs, and a closing summary.")


def _render(head: str, items: list[str], tail: str) -> str:
    if not items:
        return head + tail
    if len(items) == 1:
        body = items[0]
    else:
        body = ", ".join(items[:-1]) + ", and " + items[-1]
    return head + " Cover " + body + "." + tail


MAX_HEAD_ATTEMPTS = 40


def _fit_one(head: str, tail: str, target: int, rng: random.Random, ntok) -> tuple[str | None, int]:
    """One fitting attempt for a fixed head. Returns (text, encode_calls); text is None on miss."""
    calls = 0
    items: list[str] = []
    n = ntok(_render(head, items, tail)); calls += 1
    if n > target:
        return None, calls

    # Coarse fill: add aspect items while at least 2 tokens of budget remain. Cost is always
    # measured in context by re-encoding -- the "and" in the list tail moves as items are appended,
    # so a standalone per-item cost model would be wrong.
    pool = _ASPECTS[:]
    rng.shuffle(pool)
    pi = 0
    while target - n >= 2:
        placed = False
        for step in range(len(pool)):
            cand = pool[(pi + step) % len(pool)]
            if cand in items:
                continue
            trial = ntok(_render(head, items + [cand], tail)); calls += 1
            if trial <= target:
                items.append(cand)
                n = trial
                pi = (pi + step + 1) % len(pool)
                placed = True
                break
        if not placed:
            break

    # Fine adjustment: prefix an item with a 1-token adjective. Search every (adjective, item) pair
    # rather than sampling one -- an adjective can retokenize the following word and cost 2.
    adjs = _ADJ_1TOK[:]
    rng.shuffle(adjs)
    while n < target:
        progressed = False
        idxs = list(range(len(items)))
        rng.shuffle(idxs)
        for adj in adjs:
            for idx in idxs:
                trial_items = items[:idx] + [f"{adj} {items[idx]}"] + items[idx + 1:]
                trial = ntok(_render(head, trial_items, tail)); calls += 1
                if trial <= target:
                    items, n = trial_items, trial
                    progressed = True
                    break
            if progressed:
                break
        if not progressed:
            break

    return (_render(head, items, tail) if n == target else None), calls


def fit_exact(target: int, words: int, rng: random.Random, ntok) -> tuple[str, int]:
    """Build one prompt of EXACTLY `target` tokens. Every step is verified by re-encoding.

    Tries successive head variants until one fits exactly; a head whose own token length leaves an
    unfillable remainder is discarded rather than approximated.
    """
    tail = _tail(words)
    calls = 0
    for _ in range(MAX_HEAD_ATTEMPTS):
        head = _head(rng)
        text, c = _fit_one(head, tail, target, rng, ntok)
        calls += c
        if text is not None:
            return text, calls
    raise RuntimeError(f"no head variant fit {target} tokens in {MAX_HEAD_ATTEMPTS} attempts")


def build(args, ntok) -> tuple[list[dict], list[dict], dict]:
    sizes = [s for s, _ in args.buckets]
    weights = [w for _, w in args.buckets]

    rows: list[dict] = []
    per_bucket: dict[int, int] = {s: 0 for s in sizes}
    calls_total = 0
    for i in range(args.n_prompts):
        rng = random.Random(args.seed * 1_000_003 + i)
        target = rng.choices(sizes, weights=weights, k=1)[0]
        text, calls = fit_exact(target, args.target_words, rng, ntok)
        calls_total += calls
        per_bucket[target] += 1
        rows.append({"text": text})

    warmup: list[dict] = []
    for j in range(args.warmup_rows):
        rng = random.Random(args.seed * 7_000_003 + 500_000 + j)
        target = rng.choices(sizes, weights=weights, k=1)[0]
        text, calls = fit_exact(target, args.target_words, rng, ntok)
        calls_total += calls
        warmup.append({"text": text})

    isl = [ntok(r["text"]) for r in rows]
    chars = [len(r["text"]) for r in rows]
    uniq = len({r["text"] for r in rows})

    # Decode-side KV: a request's KV grows from ISL to ISL+OSL over its generation.
    pool_tokens = args.per_replica_tokens * args.replicas
    peak_per_req = round(st.mean(isl)) + args.osl_tokens
    manifest = {
        "seed": args.seed,
        "profile": args.profile,
        "shape": "short-ISL / long-OSL (decode-heavy)",
        "tokenizer": str(args.tokenizer),
        "isl": {
            "mode": "exact-per-bucket (tokenizer in the loop, no chars-per-token model)",
            "buckets": [{"tokens": s, "weight": w, "rows": per_bucket[s]} for s, w in args.buckets],
            "exact": len(set(isl)) <= len(sizes) and set(isl) <= set(sizes),
            "min": min(isl), "max": max(isl),
            "mean": round(st.mean(isl), 2), "median": st.median(isl),
            "stdev": round(st.pstdev(isl), 2),
        },
        "osl": {
            "controlled_by_dataset": False,
            "requested_words_in_prompt": args.target_words,
            "assumed_osl_tokens_for_kv_math": args.osl_tokens,
            "note": ("prompts request >= target_words words; run_aiperf-report.sh pins output "
                     "length via max_tokens/min_tokens/ignore_eos, which overrides the prompt"),
        },
        "prompts": {
            "total": len(rows), "unique_texts": uniq,
            "all_unique": uniq == len(rows),
            "reuse": 0, "unique_frac": 1.0,
            "chars_mean": round(st.mean(chars), 1),
            "chars_min": min(chars), "chars_max": max(chars),
            "chars_total": sum(chars),
            "tokens_total": sum(isl),
        },
        "fleet": {
            "per_replica_tokens": args.per_replica_tokens,
            "replicas": args.replicas,
            "pool_tokens": pool_tokens,
            "block_size": args.block_size,
        },
        "decode_kv": {
            "kv_tokens_at_prefill_mean": round(st.mean(isl), 1),
            "kv_tokens_at_completion_mean": peak_per_req,
            "concurrency_to_fill_one_replica": round(args.per_replica_tokens / peak_per_req, 1),
            "concurrency_to_fill_pool": round(pool_tokens / peak_per_req, 1),
            "note": ("no reusable shared prefixes: KV pressure is decode-side. A prompt of "
                     f"~{round(st.mean(isl))} tok occupies "
                     f"{-(-round(st.mean(isl)) // args.block_size)} KV block(s) at prefill."),
        },
        "warmup": {
            "file": Path(args.out).with_suffix("").name + ".warmup.jsonl",
            "prompts": len(warmup),
            "note": ("distinct prompts from the same distribution. There are no shared prefixes to "
                     "make resident; this file exists because run_aiperf-report.sh requires a "
                     "warmup file beside the dataset and to spin the server up to steady state."),
        },
        "encode_calls": calls_total,
    }
    return rows, warmup, manifest


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buckets", default="60:0.2,75:0.6,95:0.2",
                    help="Comma list of EXACT_isl_tokens:weight. Weights apply to row count.")
    ap.add_argument("--target-words", type=int, default=650,
                    help="Word count the prompt demands in its closing mandate.")
    ap.add_argument("--osl-tokens", type=int, default=900,
                    help="Output length assumed ONLY for the manifest's decode-KV math. Does not "
                         "affect the generated text.")
    ap.add_argument("--n-prompts", type=int, default=10_000)
    ap.add_argument("--warmup-rows", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260803)
    ap.add_argument("--tokenizer", type=Path, required=True,
                    help="Path to tokenizer.json (HF tokenizers format).")
    ap.add_argument("--per-replica-tokens", type=int, default=370_000)
    ap.add_argument("--replicas", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=32)
    ap.add_argument("--profile", default="sd-kv-master")
    ap.add_argument("--out", type=Path, default=Path("datasets/sd-kv-master.jsonl"))
    args = ap.parse_args()

    args.buckets = [(int(s.split(":")[0]), float(s.split(":")[1])) for s in args.buckets.split(",")]

    try:
        from tokenizers import Tokenizer
    except ImportError:
        print("ERROR: this generator needs the `tokenizers` package (it fits ISL exactly by "
              "encoding, not by a chars-per-token estimate).\n"
              "  run it with an interpreter that has it, e.g. /root/venv-aiperf/bin/python",
              file=sys.stderr)
        return 2
    tok = Tokenizer.from_file(str(args.tokenizer))

    def ntok(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False).ids)

    rows, warmup, manifest = build(args, ntok)

    out = Path(args.out)
    _write_jsonl(out, rows)
    warm_path = out.with_suffix(".warmup.jsonl")
    _write_jsonl(warm_path, warmup)
    man_path = out.with_suffix(".manifest.json")
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    i = manifest["isl"]
    print(f"Wrote {len(rows)} prompts -> {out}")
    print(f"  ISL               : EXACT per bucket, {i['min']}-{i['max']} tok "
          f"(mean {i['mean']}, median {i['median']}, sd {i['stdev']})")
    for b in i["buckets"]:
        print(f"    {b['tokens']:>3} tok : {b['rows']:>6} rows "
              f"({b['rows'] / len(rows) * 100:5.1f}%, weight {b['weight']})")
    print(f"  exact-length check: {'OK' if i['exact'] else 'FAILED'} "
          f"(every row lands on a bucket value)")
    p = manifest["prompts"]
    print(f"  uniqueness        : {p['unique_texts']}/{p['total']} distinct "
          f"({'all unique' if p['all_unique'] else 'DUPLICATES PRESENT'})")
    print(f"  chars             : mean {p['chars_mean']}, {p['chars_min']}-{p['chars_max']}, "
          f"total {p['chars_total']:,}")
    d = manifest["decode_kv"]
    print(f"  OSL               : prompt demands >= {args.target_words} words; NOT set by this "
          f"file (runner pins it)")
    print(f"  decode KV         : ~{d['kv_tokens_at_completion_mean']} tok/req at completion "
          f"(ISL+{args.osl_tokens}); {d['concurrency_to_fill_one_replica']} concurrent fills one "
          f"replica, {d['concurrency_to_fill_pool']} fills the pool")
    print(f"  encode calls      : {manifest['encode_calls']:,}")
    print(f"  manifest          : {man_path}")
    print(f"  warmup            : {warm_path}  ({len(warmup)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
