#!/usr/bin/env python3
import asyncio
import time
import numpy as np
import pandas as pd
from openai import AsyncOpenAI
import httpx
from typing import List, Dict
import threading
import warnings
import json
import boto3
import random
import requests 
import re 
import os
import glob
from typing import List
from datetime import datetime
import argparse
import shutil
from pathlib import Path
from typing import List
import itertools


try:
    import pynvml
except ImportError:
    print("Warning: 'nvidia-ml-py' not found. GPU metrics will be disabled.")
    pynvml = None

from shockWaveHelpers import (
    assess_response_cleanliness,
    derive_metrics_url,
    load_config,
    load_instruction_dataset,
    load_translation_dataset,
    GPUMonitor,
    upload_to_s3,
    move_batch_artifacts,
    generate_insights_from_aggregate,
    processOutputs,
    get_vllm_engine_internals,
    getMetaData,
    aggregate_multiple_runs_per_concurrency
)

# ==========================================================
# CLI
# ==========================================================
parser = argparse.ArgumentParser(description="ShockWave Benchmark")
parser.add_argument("--runs", type=int, default=1)
parser.add_argument("--prefix", type=str)
parser.add_argument("--max_concurrency", type=int, default=1024)
parser.add_argument("--taskType", type=str, default="LanguageTranslation")
parser.add_argument("--mock_run", type=str, default="no")
parser.add_argument("--config", type=str, default="shockWave.conf")
args = parser.parse_args()

mock_run = args.mock_run.lower() == "yes"
config = load_config(args.config)
RESULT_DIR = config["RESULT_DIR"]
os.makedirs(RESULT_DIR, exist_ok=True)
MODEL_NAME = config["MODEL_NAME"]
BASE_URL = config["BASE_URL"]
# Prefer the dedicated test bearer token; fall back to API_KEY (and finally a
# non-empty placeholder, since the OpenAI client rejects an empty api_key).
API_KEY = (config.get("TEST_API_KEY") or config.get("API_KEY") or "EMPTY").strip() or "EMPTY"
TEMPERATURE = float(config["TEMPERATURE"])
PHASE_DURATION_SEC = int(config["PHASE_DURATION_SEC"])
RAMP_UP_SEC = int(config["RAMP_UP_SEC"])
# When true, workers are started gradually across RAMP_UP_SEC (load climbs to full
# concurrency, then the measurement window begins). When false, all workers start at
# once and the run simply holds for RAMP_UP_SEC before measuring (legacy step load).
RAMP_UP = config.get("RAMP_UP", "false").strip().lower() == "true"
COOLDOWN_SEC = int(config["COOLDOWN_SEC"])
MAX_TOKENS = int(config["MAX_TOKENS"])
BUCKET_NAME = config["BUCKET_NAME"]
PREFIX = args.prefix if args.prefix else config["PREFIX"]
TRANSLATION_DATA_SET = config["TRANSLATION_DATA_SET"]
ALPACA_DATA_SET = config["ALPACA_DATA_SET"]
INPUT_TOKEN_TARGET = int(config.get("INPUT_TOKEN_TARGET", "0"))
WARMUP_REQUESTS = int(config.get("WARMUP_REQUESTS", "1"))
# Absolute minimum output tokens before a response is flagged "short_completion".
# 0 disables the check. Previously this was tied to 80% of MAX_TOKENS, which wrongly
# penalized legitimately short outputs (e.g. concise translations).
SEMANTIC_MIN_TOKENS = int(config.get("SEMANTIC_MIN_TOKENS", "0"))
# Per-request client timeout (seconds). For streaming this is httpx's per-read (per-chunk)
# timeout, so a request fails when the queue-wait-to-first-token — or any inter-chunk gap —
# exceeds it. At high concurrency on a saturated backend this is the dominant failure cause,
# so make it tunable instead of a hardcoded 60s. Raise it to measure true tail latency
# without timeout-induced failures; lower it to cap how long a stuck request blocks a worker.
CLIENT_TIMEOUT_SEC = float(config.get("CLIENT_TIMEOUT_SEC", "60"))
# Server-side metrics endpoint to scrape engine internals from.
# Configured via shockWave.conf; falls back to deriving it from BASE_URL.
METRICS_URL = config.get("METRICS_URL") or derive_metrics_url(BASE_URL)
total_requests_out = 0

# ------------------------------------------------------------------------
# REQUEST ENGINE
# ------------------------------------------------------------------------

def classify_request_failure(error_message: str) -> str:
    text = (error_message or "").lower()
    if not text:
        return "unknown_error"
    if "already borrowed" in text or "streaming error" in text:
        return "server_stream_error"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if "cancelled" in text or "canceled" in text:
        return "cancelled"
    if "connection" in text or "connect" in text or "reset" in text:
        return "transport_error"
    if "rate limit" in text or "429" in text:
        return "rate_limited"
    if "500" in text or "503" in text or "server" in text:
        return "server_error"
    return "request_error"


def summarize_failures(frame: pd.DataFrame) -> Dict[str, int]:
    if frame.empty:
        return {}
    values = frame["failure_type"].fillna("unknown_error").value_counts()
    return {str(key): int(value) for key, value in values.items()}


def _normalize_intervals(intervals: List[float]) -> List[float]:
    """Keep only non-negative chunk arrival intervals."""
    cleaned: List[float] = []
    for value in intervals:
        try:
            interval = float(value)
        except (TypeError, ValueError):
            continue
        if interval >= 0.0:
            cleaned.append(interval)
    return cleaned


def _detect_buffered_stream(
    *,
    streaming_capable: bool,
    first_token_time: float | None,
    usage_present: bool,
    out_tokens: int,
    chunk_count: int,
    interval_count: int,
) -> bool:
    """Heuristic for streams that are effectively buffered to the client."""
    if not streaming_capable:
        return True
    if first_token_time is None:
        return True
    if not usage_present or out_tokens <= 1:
        return chunk_count <= 1
    if chunk_count <= 1:
        return True
    # Large outputs delivered in one or two content events are effectively buffered.
    if out_tokens >= 16 and chunk_count <= 2:
        return True
    if out_tokens >= 32 and interval_count == 0:
        return True
    return False

async def make_request(client: AsyncOpenAI, prompt: str, request_id: int, streaming_capable: bool) -> Dict:
    # 1. Dynamically format the messages payload based on dataset type
    if isinstance(prompt, str):
        # Alpaca dataset: Wrap the flat string in a standard user role
        api_messages = [{"role": "user", "content": prompt}]
    elif isinstance(prompt, list):
        # FLORES Translation dataset: It is ALREADY a formatted messages array
        api_messages = prompt
    else:
        api_messages = [{"role": "user", "content": str(prompt)}]

    metrics = {
        "request_id": request_id, "prompt": prompt, "response": "", "ttft": 0.0,
        "e2e": 0.0, "tpot": 0.0, "in_tokens": 0, "out_tokens": 0, "itl": [], "success": False, "error": "",
        "usage_present": False, "buffered_stream": False, "chunk_count": 0, "itl_valid": False,
        "tpot_valid": False, "response_schema_clean": False, "schema_issues": [],
        "semantic_success": False, "semantic_issues": [],
        "request_start_perf": 0.0, "request_end_perf": 0.0, "failure_type": ""
    }

    start_time = time.perf_counter()
    metrics["request_start_perf"] = start_time
    first_token_time = None
    last_token_time = None

    try:
        if streaming_capable:
            stream = await client.chat.completions.create(
                model=MODEL_NAME,
                messages=api_messages, 
                max_tokens=MAX_TOKENS,
                stream=True,
                stream_options={"include_usage": True},
                temperature=TEMPERATURE
            )
            async for chunk in stream:
                now = time.perf_counter()
                if chunk.choices and len(chunk.choices) > 0:
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        metrics["chunk_count"] += 1
                        metrics["response"] += delta.content
                        if first_token_time is None:
                            first_token_time = now
                            metrics["ttft"] = (first_token_time - start_time) * 1000
                        if last_token_time is not None:
                            metrics["itl"].append((now - last_token_time) * 1000)
                        last_token_time = now

                if chunk.usage:
                    metrics["in_tokens"] = chunk.usage.prompt_tokens
                    metrics["out_tokens"] = chunk.usage.completion_tokens
                    metrics["usage_present"] = True
        else:
            completion = await client.chat.completions.create(
                model=MODEL_NAME,
                messages=api_messages,
                max_tokens=MAX_TOKENS,
                stream=False,
                temperature=TEMPERATURE
            )
            metrics["response"] = (completion.choices[0].message.content or "") if completion.choices else ""
            metrics["chunk_count"] = 1 if metrics["response"] else 0
            if completion.usage:
                metrics["in_tokens"] = completion.usage.prompt_tokens
                metrics["out_tokens"] = completion.usage.completion_tokens
                metrics["usage_present"] = True

        end_time = time.perf_counter()
        metrics["request_end_perf"] = end_time
        post_first_token_ms = ((end_time - first_token_time) * 1000) if first_token_time else 0.0
        candidate_tpot = 0.0
        if first_token_time and metrics["usage_present"] and metrics["out_tokens"] > 1:
            candidate_tpot = post_first_token_ms / (metrics["out_tokens"] - 1)
        metrics["itl"] = _normalize_intervals(metrics["itl"])
        metrics["buffered_stream"] = _detect_buffered_stream(
            streaming_capable=streaming_capable,
            first_token_time=first_token_time,
            usage_present=metrics["usage_present"],
            out_tokens=metrics["out_tokens"],
            chunk_count=metrics["chunk_count"],
            interval_count=len(metrics["itl"]),
        )

        if (
            first_token_time and
            metrics["usage_present"] and
            metrics["out_tokens"] > 1 and
            not metrics["buffered_stream"] and
            candidate_tpot > 0.0
        ):
            metrics["tpot"] = candidate_tpot
            metrics["tpot_valid"] = True

        # ITL is pure inter-chunk timing — it needs no token usage. Validity depends only
        # on having a real (non-buffered) incremental stream with at least one measured
        # interval. Decoupling from usage_present recovers ITL even when the server omits
        # a usage frame (the buffered_stream guard already rejects coalesced/1-chunk streams).
        if (
            first_token_time and
            not metrics["buffered_stream"] and
            len(metrics["itl"]) >= 1
        ):
            metrics["itl_valid"] = True
        else:
            metrics["itl"] = []

        metrics["e2e"] = (end_time - start_time) * 1000
        cleanliness = assess_response_cleanliness(metrics["response"])
        metrics["response_schema_clean"] = cleanliness["clean"]
        metrics["schema_issues"] = cleanliness["issues"]
        semantic_issues = list(cleanliness["issues"])
        if (
            SEMANTIC_MIN_TOKENS > 0
            and metrics["usage_present"]
            and metrics["out_tokens"] < SEMANTIC_MIN_TOKENS
        ):
            semantic_issues.append("short_completion")
        if metrics["buffered_stream"]:
            semantic_issues.append("buffered_stream")
        metrics["semantic_issues"] = semantic_issues

        if not metrics["response"] and not metrics["usage_present"]:
            metrics["error"] = "empty_stream_response"
            metrics["failure_type"] = "empty_stream"
            metrics["success"] = False
        else:
            metrics["success"] = True
            metrics["semantic_success"] = len(semantic_issues) == 0
    except Exception as e:
        metrics["request_end_perf"] = time.perf_counter()
        metrics["error"] = str(e)
        metrics["failure_type"] = classify_request_failure(metrics["error"])
        metrics["success"] = False
    return metrics

# [FIXED] Prompt is now passed as a list so the worker picks a new one per request
async def steady_worker(client, stop_event, prompts, results, request_counter, streaming_capable):
    global total_requests_out
    while not stop_event.is_set():
        req_id = next(request_counter)
        prompt = random.choice(prompts)
        #print("**************************************************")
        #print("Prompt:", prompt)
        #print("**************************************************")
        result = await make_request(client, prompt, req_id, streaming_capable)
        results.append(result)
        total_requests_out = total_requests_out + 1
        await asyncio.sleep(0) # yield to other threads before sending the next request  #Bhasker
        #print("**************************************************")
        #print("result:", result)
        #print("**************************************************")


async def warmup_client(client, prompts, request_counter, warmup_requests: int, streaming_capable: bool):
    if warmup_requests <= 0 or not prompts:
        return

    print(f"Warming up endpoint with {warmup_requests} request(s) before measurement...")
    for _ in range(warmup_requests):
        req_id = next(request_counter)
        prompt = random.choice(prompts)
        result = await make_request(client, prompt, req_id, streaming_capable)
        status = "ok" if result["success"] else f"failed ({result['error']})"
        print(f"Warmup request {req_id}: {status}")

# ------------------------------------------------------------------------
# MAIN BENCHMARK LOOP 
# ------------------------------------------------------------------------
async def run_sweep(promptList, batch_prefix, runId, currentConcurrencyLevel):
    global total_requests_out
    # [FIXED] Added a timeout to the client so stuck connections drop eventually.
    # [FIXED] Raise httpx pool limits: the OpenAI SDK default caps at 1000 connections,
    # which silently throttles concurrency levels above ~1000 (workers block on the pool
    # instead of issuing requests). Unbounded limits let the configured concurrency reach
    # the server. NOTE: requires OS file-descriptor headroom (raise `ulimit -n`).
    http_client = httpx.AsyncClient(
        timeout=CLIENT_TIMEOUT_SEC,
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
    )
    client = AsyncOpenAI(
        base_url=BASE_URL, api_key=API_KEY, timeout=CLIENT_TIMEOUT_SEC, http_client=http_client
    )
    print("METRICS URL ************************** : ", METRICS_URL) 
    runtime_info = await get_vllm_engine_internals(METRICS_URL) or {}
    streaming_capable =True # bool(runtime_info.get("streaming_capable", False))

    # Start GPU Monitor
    monitor = GPUMonitor()
    print(f"\n{'='*100}\n{'STEADY-STATE BENCHMARK':^100}\n{'='*100}")
    if not streaming_capable:
        print(
            "Server does not advertise true incremental streaming "
            f"(mode={runtime_info.get('streaming_mode', 'unknown')}); "
            "benchmarking will use non-streaming chat completions and suppress token-stream metrics."
        )
    """
    if not bool(runtime_info.get("startup_warmup_succeeded", False)):
        print(
            "Server reports startup warmup has not completed successfully; "
            "initial requests may still be unstable."
        )
    if int(runtime_info.get("engine_restart_count", 0) or 0) > 0:
        print(
            "Server reports the async engine has already restarted "
            f"{int(runtime_info.get('engine_restart_count', 0) or 0)} time(s) before measurement."
        )
    """

    request_counter = itertools.count()
    await warmup_client(client, promptList, request_counter, WARMUP_REQUESTS, streaming_capable)

    """
    concurrency_phase_duration_map = {
            256: 180,
            512: 180,
            1024: 180,
            1300: 300,
            1600: 600,
            2056: 900,
            2400: 1200,
            2800: 1800,
            3400: 2400
            }
    """

    for c in currentConcurrencyLevel:
        print(f"\n================ STARTING CONCURRENCY: {c} =====================\n")
        monitor.start()
        results = []
        stop_event = asyncio.Event()
        # [FIXED] Reset the global per phase. The previous `total_request_out` was a
        # misspelled local that was never read, so the global counter accumulated across
        # all phases/runs and the drain guard below ("wait until c requests complete")
        # only ever held on the first phase.
        total_requests_out = 0

        # [FIXED] Pass the whole list of prompts, not a single choice
        def _spawn_worker():
            return asyncio.create_task(
                steady_worker(client, stop_event, promptList, results, request_counter, streaming_capable)
            )

        if RAMP_UP and c > 1 and RAMP_UP_SEC > 0:
            # Gradual ramp: stagger the c worker starts evenly across RAMP_UP_SEC so the
            # offered load climbs to full concurrency instead of being applied as an
            # instantaneous step. Total stagger time ≈ RAMP_UP_SEC; the measurement
            # window below then runs entirely at full concurrency.
            print(f"Ramping up {c} workers over {RAMP_UP_SEC}s...")
            interval = RAMP_UP_SEC / c
            workers = []
            for _ in range(c):
                workers.append(_spawn_worker())
                await asyncio.sleep(interval)
        else:
            # Legacy step load: start every worker at once, then hold for RAMP_UP_SEC
            # before measurement begins.
            workers = [_spawn_worker() for _ in range(c)]
            await asyncio.sleep(RAMP_UP_SEC)
        
        # [FIXED] Capture engine state while requests are actually running
        engine_snapshot = await get_vllm_engine_internals(METRICS_URL)
        print(f"************ ENGINE Snapshot ************\n", engine_snapshot)

        phase_start = time.perf_counter()

        # [FIXED] Steady-state uses a single fixed measurement window of PHASE_DURATION_SEC,
        # giving every concurrency level a comparable window (and thus comparable RPS).
        # The previous `while total_requests_out < c: sleep(5)` guard was both weak and
        # unsafe: at concurrency c a multi-minute phase completes far more than c requests
        # within the first seconds (so it was a no-op), while a saturated server that never
        # reaches c completions would extend the window indefinitely and skew the metrics.
        # Stopping new sends here and draining in-flight requests via the bounded
        # asyncio.wait() grace period below is the correct steady-state shutdown.
        # (A phase with zero successful requests is handled explicitly downstream.)
        phase_time_sec = PHASE_DURATION_SEC  # concurrency_phase_duration_map[c]
        await asyncio.sleep(phase_time_sec)

        # Signal workers to stop issuing new requests; in-flight requests drain below.
        stop_event.set()
        phase_end = time.perf_counter()

        print(f"Total requests sent for this concurrency - {total_requests_out}")

        # [FIXED] Bound the drain with a grace period. The previous ALL_COMPLETED (no
        # timeout) contradicted the comment above and waited indefinitely, so a single
        # wedged request could stall the whole phase (up to the 60s client timeout) and
        # the cancel-pending block below was dead code. With a timeout, workers still
        # mid-flight after the grace period land in `pending` and get cancelled.
        done, pending = await asyncio.wait(workers, timeout=10.0)  # 10 seconds grace period

        # Force cancel any worker that is still hung on the network
        for task in pending:
            task.cancel()
            
        # Clear them from the event loop cleanly
        await asyncio.gather(*pending, return_exceptions=True)
        
        total_duration = phase_end - phase_start
        monitor.stop()
        final_engine_snapshot = await get_vllm_engine_internals(METRICS_URL) or engine_snapshot or runtime_info

        json_filename = f"{RESULT_DIR}/{runId}_concurrency_{c}.json"
        with open(json_filename, "w") as f:
            json.dump(results, f, indent=2)

        df = pd.DataFrame(results)
        if df.empty:
            print(f"No request results were collected for concurrency {c}.")
            await asyncio.sleep(COOLDOWN_SEC)
            continue

        in_window = (df["request_end_perf"] >= phase_start) & (df["request_end_perf"] <= phase_end)
        measured_df = df[in_window].copy()
        successful = measured_df[measured_df["success"] == True]
        failed = measured_df[measured_df["success"] == False]
        num_success = len(successful)
        num_failed = len(failed)
        outside_window_success = len(df[(df["success"] == True) & (~in_window)])
        outside_window_failures = len(df[(df["success"] == False) & (~in_window)])
        measured_failure_breakdown = summarize_failures(failed)
        outside_window_failure_breakdown = summarize_failures(df[(df["success"] == False) & (~in_window)])

        if num_success == 0:
            print("No successful requests completed inside the measurement window.")
            print(
                f"Measured failures: {num_failed}, "
                f"completed after window: {outside_window_success}, "
                f"failed after window: {outside_window_failures}"
            )
            if measured_failure_breakdown:
                print(f"Measured failure breakdown: {measured_failure_breakdown}")
            if outside_window_failure_breakdown:
                print(f"Post-window failure breakdown: {outside_window_failure_breakdown}")
            await asyncio.sleep(COOLDOWN_SEC)
            continue

        exact_usage = successful[successful["usage_present"] == True]
        total_in_tokens = exact_usage["in_tokens"].sum()
        total_out_tokens = exact_usage["out_tokens"].sum()
        rps = num_success / total_duration
        out_tok_sec = total_out_tokens / total_duration
        in_tok_sec = total_in_tokens / total_duration

        def get_stats(series):
            if series.empty or series.isna().all():
                return {"avg": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0}
            return {
                "avg": series.mean(), "p50": series.quantile(0.50), "p90": series.quantile(0.90),
                "p95": series.quantile(0.95), "p99": series.quantile(0.99)
             }

        ttft_stats = get_stats(successful[successful["buffered_stream"] == False]["ttft"])
        e2e_stats = get_stats(successful["e2e"])
        tpot_stats = get_stats(successful[successful["tpot_valid"] == True]["tpot"])

        all_itls = [
            value
            for sublist in successful[successful["itl_valid"] == True]["itl"]
            if isinstance(sublist, list)
            for value in sublist
        ]
        if all_itls:
            itl_avg = np.mean(all_itls)
            itl_p50 = np.percentile(all_itls, 50)
            itl_p95 = np.percentile(all_itls, 95)
            itl_p90 = np.percentile(all_itls, 90)
            itl_p99 = np.percentile(all_itls, 99)
        else:
            itl_avg = itl_p50 = itl_p90 = itl_p95 = itl_p99 = 0

        gpu_stats = monitor.get_stats()
        diagnostics = {
            "usage_coverage_pct": (len(exact_usage) / num_success) * 100 if num_success else 0.0,
            "clean_response_rate_pct": successful["response_schema_clean"].mean() * 100 if num_success else 0.0,
            "semantic_success_rate_pct": successful["semantic_success"].mean() * 100 if num_success else 0.0,
            "buffered_stream_rate_pct": successful["buffered_stream"].mean() * 100 if num_success else 0.0,
            "valid_tpot_requests": int(successful["tpot_valid"].sum()) if num_success else 0,
            "valid_itl_requests": int(successful["itl_valid"].sum()) if num_success else 0,
            "engine_mode": final_engine_snapshot.get("mode"),
            "streaming_mode": final_engine_snapshot.get("streaming_mode"),
            "engine_restart_count": int(final_engine_snapshot.get("engine_restart_count", 0) or 0),
            "startup_warmup_succeeded": bool(final_engine_snapshot.get("startup_warmup_succeeded", False)),
            "outside_window_success": outside_window_success,
            "outside_window_failures": outside_window_failures,
            # In-window failures grouped by cause (timeout vs transport/server/rate-limit),
            # so a saturated-backend timeout storm is distinguishable from real errors.
            "failure_breakdown": measured_failure_breakdown,
        }
        
        # [FIXED] Pass batch globals safely (using global references initialized in main)
        processOutputs(batch_prefix, runId, num_success, num_failed, c, total_duration, total_in_tokens, total_out_tokens,
             rps, out_tok_sec, ttft_stats, tpot_stats, itl_avg, itl_p50, itl_p90, itl_p95, itl_p99, 
             e2e_stats, gpu_stats, mock_run, config, diagnostics)

        await asyncio.sleep(COOLDOWN_SEC)


if __name__ == "__main__":
    total_runs = args.runs
    taskType = args.taskType

    batch_time = datetime.now().strftime("%Y-%m-%dT%H%M")
    batch_prefix = f"{args.prefix}-{batch_time}"

    concurrency_levels = [2, 256, 512, 1024, 1300, 1600, 2056, 2400, 2800, 3400]
#    current_c = 4
#    while current_c <= args.max_concurrency:
#        concurrency_levels.append(current_c)
#        current_c *= 2 

    if taskType == "LanguageTranslation":
        promptList = load_translation_dataset(TRANSLATION_DATA_SET)
    else:
        promptList = load_instruction_dataset(ALPACA_DATA_SET, INPUT_TOKEN_TARGET)

    for run_num in range(1, total_runs + 1):
        runId = f"{batch_prefix}-{run_num}"
        print(f"\n{'-'*90}\nRUN {run_num} / {total_runs} (Run ID: {runId})\n{'-'*90}")
        try:
            start_time = time.time()
            asyncio.run(run_sweep(promptList, batch_prefix , runId, concurrency_levels))
            elapsed = time.time() - start_time
            # [FIXED] Removed the undefined 'c' variable from this print statement
            print(f"******* COMPLETED RUN {runId}. Elapsed Time: {elapsed:.2f} seconds *************")
        except Exception as e:
            print(f"Phase failed: {e}")
            continue

    try:
        aggregate_multiple_runs_per_concurrency(base_run_prefix=batch_prefix, bucketName=BUCKET_NAME, mock_run=mock_run, expected_runs=total_runs)
    except Exception as e:
        print(f"Aggregation skipped due to error: {e}")

    # Optional: Send Insights
    try:
        generate_insights_from_aggregate(base_run_prefix=batch_prefix, bucketName=BUCKET_NAME, mock_run=mock_run)
    except Exception as e:
        print(f"Insights Generation skipped due to error: {e}")

    ############# Cleanup - Move all artifacts
    moved = move_batch_artifacts(batch_prefix, RESULT_DIR)
