import asyncio
import json
import os
import random
import time
import threading
import pandas as pd
import numpy as np
import requests
import re
import boto3
import glob
from pathlib import Path
from typing import List, Dict
from datetime import datetime
from urllib.parse import urlsplit, urlunsplit

try:
    import pynvml
except ImportError:
    pynvml = None


# ==========================================================
# CONFIG
# ==========================================================
def load_config(path: str) -> dict:
    config = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            k, v = line.split("=", 1)
            config[k.strip()] = v.strip()
    return config


# ==========================================================
# DATASET LOADERS
# ==========================================================
def load_instruction_dataset(file_path, input_token_target, sample_size=2000):
    prompts = []
    with open(file_path, "r") as f:
        data = json.load(f)

    target_chars = input_token_target * 4

    for ex in data:
        instr = ex.get("instruction", "").strip()
        inp = ex.get("input", "").strip()
        full = f"{instr}\n{inp}".strip()

        if len(full) > target_chars:
            full = full[:target_chars]
        else:
            while len(full) < target_chars:
                full += " " + instr

        prompts.append(full)

    random.shuffle(prompts)
    return prompts[:sample_size]


def load_translation_dataset(file_path, sample_size=2000):
    if not os.path.exists(file_path):
        return []

    with open(file_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    prompts = []
    for item in dataset.get("data", []):
        messages = item.get("payload", {}).get("messages")
        if messages:
            prompts.append(messages)

    if sample_size < len(prompts):
        prompts = random.sample(prompts, sample_size)

    return prompts


# ==========================================================
# GPU MONITOR (FULL METRICS RETAINED)
# ==========================================================
class GPUMonitor:
    def __init__(self, interval=0.05):
        self.interval = interval
        self.running = False
        self.data = []
        self.thread = None
        self.available = False

        if pynvml:
            try:
                pynvml.nvmlInit()
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                self.available = True
            except Exception:
                self.available = False

    def start(self):
        if not self.available:
            return
        self.running = True
        self.data = []
        self.thread = threading.Thread(target=self._loop)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()

    def _loop(self):
        while self.running:
            pow_draw = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
            util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            sm_clock = pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_SM)
            mem_clock = pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_MEM)
            pcie_tx = pynvml.nvmlDeviceGetPcieThroughput(self.handle, pynvml.NVML_PCIE_UTIL_TX_BYTES)
            pcie_rx = pynvml.nvmlDeviceGetPcieThroughput(self.handle, pynvml.NVML_PCIE_UTIL_RX_BYTES)

            self.data.append({
                "timestamp": time.time(),
                "power_W": pow_draw,
                "gpu_util_pct": util.gpu,
                "mem_used_GB": mem.used / 1024**3,
                "sm_util": util.gpu,
                "hbm_util": util.memory,
                "sm_clock_mhz": sm_clock,
                "mem_clock_mhz": mem_clock,
                "pcie_tx_kbps": pcie_tx,
                "pcie_rx_kbps": pcie_rx
            })
            time.sleep(self.interval)

    def get_stats(self):
        if not self.data:
            return {k: 0 for k in [
                "avg_power_W","max_power_W","avg_util_pct","max_mem_GB","energy_kwh",
                "sm_util","hbm_util","sm_clock_mhz","mem_clock_mhz",
                "pcie_tx_kbps","pcie_rx_kbps"
            ]}

        df = pd.DataFrame(self.data)
        avg_power = df["power_W"].mean()
        duration_s = df["timestamp"].max() - df["timestamp"].min()
        energy_kwh = (avg_power * duration_s) / 3_600_000

        return {
            "avg_power_W": avg_power,
            "max_power_W": df["power_W"].max(),
            "avg_util_pct": df["gpu_util_pct"].mean(),
            "max_mem_GB": df["mem_used_GB"].max(),
            "energy_kwh": energy_kwh,
            "sm_util": df["sm_util"].mean(),
            "hbm_util": df["hbm_util"].mean(),
            "sm_clock_mhz": df["sm_clock_mhz"].mean(),
            "mem_clock_mhz": df["mem_clock_mhz"].mean(),
            "pcie_tx_kbps": df["pcie_tx_kbps"].mean(),
            "pcie_rx_kbps": df["pcie_rx_kbps"].mean(),
        }


# ==========================================================
# S3 Upload (Mock Aware)
# ==========================================================
def upload_to_s3(local_file, bucket, key, mock_run=False):
    if mock_run:
        print(f"[MOCK RUN] Skipping S3 upload: {local_file}")
        return

    session = boto3.Session(profile_name="my-longrun")
    s3 = session.client("s3")
    # [FIXED] Upload through the profile-scoped client. The previous code uploaded via
    # boto3.client("s3") (default credential chain), silently ignoring the my-longrun
    # profile created just above.
    s3.upload_file(local_file, bucket, key)


def derive_metrics_url(base_url: str) -> str:
    """Convert an OpenAI-compatible base URL into the server metrics endpoint."""
    parts = urlsplit(base_url)
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    metrics_path = f"{path}/metrics" if path else "/metrics"
    return urlunsplit((parts.scheme, parts.netloc, metrics_path, "", ""))


def assess_response_cleanliness(response: str) -> Dict[str, object]:
    """Flag outputs that violate stateless chat or obvious workload expectations."""
    text = (response or "").strip()
    issues: List[str] = []

    if not text:
        issues.append("empty_response")
    if re.fullmatch(r"(?is)(ok|okay|sure|hello)[.!]?", text):
        issues.append("trivial_response")
    if re.search(r"\b(System|User|Assistant):", text):
        issues.append("role_leakage")
    if text.startswith("Translate and analyze:"):
        issues.append("prompt_echo")
    if re.search(r"https?://|```|\\begin\{code\}|\\end\{code\}", text):
        issues.append("artifact_leakage")
    if re.search(r"[🔍🌟]{5,}", text):
        issues.append("symbol_garbage")

    return {
        "clean": len(issues) == 0,
        "issues": issues,
    }

from datetime import datetime
def getMetaData(batch_prefix: str, batch_time, config: dict) -> dict:
    """
    Fully config-driven metadata builder.
    No hardcoded values.
    Preserves original output schema exactly.
    """

    # -----------------------------
    # Timestamp Formatting (unchanged logic)
    # -----------------------------
    if isinstance(batch_time, str):
        try:
            parsed_time = datetime.strptime(batch_time, "%Y-%m-%dT%H%M")
            formatted_batch_time = parsed_time.strftime("%Y-%m-%d %H:%M:00")
        except ValueError:
            formatted_batch_time = batch_time
    else:
        formatted_batch_time = batch_time.strftime("%Y-%m-%d %H:%M:00")

    # -----------------------------
    # Input/Output Tokens
    # -----------------------------
    input_token_target = config.get("INPUT_TOKEN_TARGET", "0")
    output_token_target = config.get("OUTPUT_TOKEN_TARGET", "0")
    input_output_tokens = f"{input_token_target}/{output_token_target}"

    # -----------------------------
    # Metadata Map (Schema Preserved)
    # -----------------------------
    metaData = {
        "run_id": batch_prefix,
        "testRunTimestamp": formatted_batch_time,
        "productName": config.get("PRODUCT_NAME", ""),
        "designation": config.get("DESIGNATION", ""),
        "useCase": config.get("USE_CASE", ""),
        "modelName": config.get("MODEL_NAME", ""),
        "datasetName": config.get("DATASET_NAME", ""),
        "inputOutputTokens": input_output_tokens,
        "hardwarePlatform": config.get("HARDWARE_PLATFORM", ""),
        "testRunLabel": config.get("TEST_RUN_LABEL", ""),
        "productVersion": config.get("PRODUCT_VERSION", ""),
        "configProfile": config.get("CONFIG_PROFILE", ""),
        "envVars": config.get("ENV_VARS", ""),
        "otherConfigs": config.get("OTHER_CONFIGS", ""),
        "notes": config.get("NOTES", "")
    }

    return metaData

async def get_vllm_engine_internals(metrics_url: str):
    try:
        response = await asyncio.to_thread(requests.get, metrics_url, timeout=1.5)
        if response.status_code != 200:
            return None
        content_type = response.headers.get("content-type", "")
        stats = {
            "kv_cache_usage": None,
            "prefix_cache_hits": None,
            "num_running": 0,
            "num_waiting": 0,
            "streaming_capable": False,
            "streaming_mode": None,
            "engine_restart_count": 0,
            "startup_warmup_succeeded": False,
            "source": "unknown",
        }

        if "application/json" in content_type:
            payload = response.json()
            stats["num_running"] = int(payload.get("active_requests", 0) or 0)
            stats["num_waiting"] = int(payload.get("queue_size", 0) or 0)
            stats["mode"] = payload.get("mode")
            stats["speculation_enabled"] = payload.get("speculation_enabled")
            stats["speculation_backend"] = payload.get("speculation_backend")
            stats["streaming_capable"] = bool(payload.get("streaming_capable", False))
            stats["streaming_mode"] = payload.get("streaming_mode")
            stats["engine_restart_count"] = int(payload.get("engine_restart_count", 0) or 0)
            stats["startup_warmup_succeeded"] = bool(payload.get("startup_warmup_succeeded", False))
            stats["source"] = "cassandra_json"
            return stats

        content = response.text
        stats["source"] = "prometheus_text"

        def _scrape(*patterns):
            """Return the first numeric match across the given regexes, else None."""
            for pattern in patterns:
                match = re.search(pattern, content)
                if match:
                    return float(match.group(1))
            return None

        # The CogniForge gateway re-exposes normalized engine internals under
        # cogniforge_fleet_* / cogniforge_backend_* names (NOT vLLM's vllm:* names),
        # so try those first and fall back to a raw vLLM endpoint for portability.
        # Fleet gauges are unlabeled; the per-backend prefix-cache gauge carries labels.
        kv = _scrape(
            r'cogniforge_fleet_kv_cache_usage_ratio_max\s+([\d.]+)',  # 0..1 fraction
            r'vllm:gpu_cache_usage_perc\s+([\d.]+)',
        )
        if kv is not None and kv >= 0:
            stats["kv_cache_usage"] = kv * 100
        hits = _scrape(
            r'cogniforge_backend_prefix_cache_hit_rate\{[^}]*\}\s+([\d.]+)',  # 0..1 fraction
            r'vllm:gpu_prefix_cache_hits\s+([\d.]+)',
        )
        if hits is not None:
            stats["prefix_cache_hits"] = hits
        run = _scrape(
            r'cogniforge_fleet_running_requests\s+([\d.]+)',
            r'vllm:num_requests_running\s+([\d.]+)',
        )
        wait = _scrape(
            r'cogniforge_fleet_waiting_requests\s+([\d.]+)',
            r'vllm:num_requests_waiting\s+([\d.]+)',
        )
        if run is not None:
            stats["num_running"] = int(run)
        if wait is not None:
            stats["num_waiting"] = int(wait)
        return stats
    except Exception:
        return None

     


def processOutputs(batch_prefix, runId, num_success, num_failed, concurrency, total_duration, total_in_tokens, 
                   total_out_tokens, rps, out_tok_sec, ttft_stats, tpot_stats, itl_avg, itl_p50, 
                   itl_p90, itl_p95, itl_p99, e2e_stats, gpu_stats, mock_run, config, diagnostics):
    total_requests = num_success + num_failed
    success_rate = (num_success / total_requests)*100 if total_requests else 0
    input_tokens_per_request = total_in_tokens / num_success if num_success else 0
    output_tokens_per_request = total_out_tokens / num_success if num_success else 0
    input_tokens_per_sec = total_in_tokens / total_duration if total_duration else 0
    output_tokens_per_sec = total_out_tokens / total_duration if total_duration else 0

    energy_cost = gpu_stats["energy_kwh"] * float(config.get("KWH_PRICE"))
    total_tokens = total_in_tokens + total_out_tokens
    BUCKET_NAME = config["BUCKET_NAME"]

    # Formula Cost Per Million Tokens: (Cost / Total Tokens) * 1,000,000
    cpmt = (energy_cost / total_tokens) * 1_000_000 if total_tokens else 0

    # -----------------------------
    #  PRINT TO CONSOLE
    # -----------------------------

    print("\n" + "=" * 60)
    print(f"SUMMARY METRICS ({runId})")
    print("=" * 60)
    print(f"{'Successful Requests':<30} | {num_success}")
    print(f"{'Failed Requests':<30} | {num_failed}")
    print(f"{'Total Duration (s)':<30} | {total_duration:.2f}")
    print(f"{'Requests Per Sec':<30} | {rps:.2f}")
    print(f"{'Total Input Tokens':<30} | {int(total_in_tokens)}")
    print(f"{'Total Output Tokens':<30} | {int(total_out_tokens)}")
    print(f"{'Output Tokens/sec':<30} | {output_tokens_per_sec:.2f}")
    print(f"{'Usage Coverage (%)':<30} | {diagnostics['usage_coverage_pct']:.1f}")
    print(f"{'Clean Response Rate (%)':<30} | {diagnostics['clean_response_rate_pct']:.1f}")
    print(f"{'Semantic Success Rate (%)':<30} | {diagnostics['semantic_success_rate_pct']:.1f}")
    print(f"{'Buffered Stream Rate (%)':<30} | {diagnostics['buffered_stream_rate_pct']:.1f}")
    print(f"{'Valid TPOT Requests':<30} | {diagnostics['valid_tpot_requests']}")
    print(f"{'Valid ITL Requests':<30} | {diagnostics['valid_itl_requests']}")
    if diagnostics.get("engine_mode") is not None:
        print(f"{'Engine Mode':<30} | {diagnostics['engine_mode']}")
    if diagnostics.get("streaming_mode") is not None:
        print(f"{'Streaming Mode':<30} | {diagnostics['streaming_mode']}")
    print(f"{'Engine Restart Count':<30} | {int(diagnostics.get('engine_restart_count', 0))}")
    print(f"{'Startup Warmup OK':<30} | {bool(diagnostics.get('startup_warmup_succeeded', False))}")
    print(f"{'Completed After Window':<30} | {diagnostics['outside_window_success']}")
    print(f"{'Failed After Window':<30} | {diagnostics['outside_window_failures']}")
    # Failure cause split: distinguishes client read-timeouts (queue-wait > CLIENT_TIMEOUT_SEC
    # on a saturated backend) from genuine transport/server/rate-limit errors. Console-only —
    # the CSV schema is unchanged.
    failure_breakdown = diagnostics.get("failure_breakdown") or {}
    if failure_breakdown:
        timeouts = failure_breakdown.get("timeout", 0)
        other = sum(v for k, v in failure_breakdown.items() if k != "timeout")
        print(f"{'Failed: timeouts':<30} | {timeouts}")
        print(f"{'Failed: other errors':<30} | {other}")
        ordered = sorted(failure_breakdown.items(), key=lambda kv: kv[1], reverse=True)
        detail = ", ".join(f"{cause}={count}" for cause, count in ordered)
        print(f"{'Failure breakdown':<30} | {detail}")

    print("\nLATENCY (ms)")
    print("-" * 60)
    print(f"{'Metric':<10} | {'Avg':<8} | {'p50':<8} | {'p95':<8} | {'p99':<8}")
    print("-" * 60)
    print(f"{'TTFT':<10} | {ttft_stats['avg']:<8.0f} | {ttft_stats['p50']:<8.0f} | {ttft_stats['p95']:<8.0f} | {ttft_stats['p99']:<8.0f}")
    print(f"{'TPOT':<10} | {tpot_stats['avg']:<8.1f} | {tpot_stats['p50']:<8.1f} | {tpot_stats['p95']:<8.1f} | {tpot_stats['p99']:<8.1f}")
    print(f"{'ITL(est)':<10} | {itl_avg:<8.1f} | {itl_p50:<8.1f} | {itl_p95:<8.1f} | {itl_p99:<8.1f}")
    print(f"{'E2E':<10} | {e2e_stats['avg']:<8.0f} | {e2e_stats['p50']:<8.0f} | {e2e_stats['p95']:<8.0f} | {e2e_stats['p99']:<8.0f}")

    print("\nGPU / COST")
    print("-" * 60)
    print(f"{'Avg GPU Power (W)':<30} | {gpu_stats['avg_power_W']:.1f}")
    print(f"{'Max GPU Power (W)':<30} | {gpu_stats['max_power_W']:.1f}")
    print(f"{'Avg GPU Util (%)':<30} | {gpu_stats['avg_util_pct']:.1f}")
    print(f"{'SM Util':<30} | {gpu_stats['sm_util']:.2f}")
    print(f"{'HBM Util':<30} | {gpu_stats['hbm_util']:.2f}")
    print(f"{'Energy (kWh)':<30} | {gpu_stats['energy_kwh']:.4f}")
    print("=" * 60)
    if diagnostics["usage_coverage_pct"] < 100:
        print("NOTE: Token throughput is based only on responses that returned exact usage.")
    if diagnostics["buffered_stream_rate_pct"] > 0:
        print("NOTE: Buffered pseudo-streams were detected; TTFT/TPOT/ITL may be suppressed for those requests.")
    if diagnostics["valid_itl_requests"] > 0:
        print("NOTE: ITL(est) is derived from inter-chunk arrival time for streamed content deltas.")

    header = ["run_id", "concurrency", "total_requests", "total_duration_sec",
              "requests_per_sec", "success_rate", "total_input_tokens",
              "input_tokens_per_request", "input_tokens_per_sec", "total_output_tokens",
              "output_tokens_per_request", "output_tokens_per_sec", "e2e_latency_avg_ms",
              "e2e_latency_p50_ms", "e2e_latency_p90_ms", "e2e_latency_p95_ms", "e2e_latency_p99_ms",
              "tpot_avg_ms", "tpot_p50_ms", "tpot_p90_ms", "tpot_p95_ms", "tpot_p99_ms", "ttft_avg_ms",
              "ttft_p50_ms", "ttft_p90_ms", "ttft_p95_ms", "ttft_p99_ms", "inter_token_latency_avg_ms",
              "inter_token_latency_p50_ms", "inter_token_latency_p90_ms", "inter_token_latency_p95_ms",
              "inter_token_latency_p99_ms", "gpu_avg_power_w", "gpu_max_power_w", "gpu_avg_util_pct",
              "gpu_sm_util", "gpu_hbm_util", "gpu_energy_kwh", "gpu_sm_clock_mhz", "gpu_mem_clock_mhz",
              "gpu_pcie_tx_kbps", "gpu_pcie_rx_kbps", "gpu_energy_cost($)", "cost_per_million_tokens($)",
              "usage_coverage_pct", "clean_response_rate_pct", "semantic_success_rate_pct", "buffered_stream_rate_pct",
              "valid_tpot_requests", "valid_itl_requests"]

    row = [runId, concurrency, total_requests, total_duration, rps, success_rate, total_in_tokens,
           input_tokens_per_request, input_tokens_per_sec, total_out_tokens, output_tokens_per_request,
           output_tokens_per_sec, e2e_stats['avg'], e2e_stats['p50'], e2e_stats['p90'], e2e_stats['p95'],
           e2e_stats['p99'], tpot_stats['avg'], tpot_stats['p50'], tpot_stats['p90'], tpot_stats['p95'],
           tpot_stats['p99'], ttft_stats['avg'], ttft_stats['p50'], ttft_stats['p90'], ttft_stats['p95'],
           ttft_stats['p99'], itl_avg, itl_p50, itl_p90, itl_p95, itl_p99, gpu_stats['avg_power_W'],
           gpu_stats['max_power_W'], gpu_stats['avg_util_pct'], gpu_stats['sm_util'], gpu_stats['hbm_util'],
           gpu_stats['energy_kwh'], gpu_stats['sm_clock_mhz'], gpu_stats['mem_clock_mhz'],
           gpu_stats['pcie_tx_kbps'], gpu_stats['pcie_rx_kbps'], energy_cost, cpmt,
           diagnostics["usage_coverage_pct"], diagnostics["clean_response_rate_pct"],
           diagnostics["semantic_success_rate_pct"], diagnostics["buffered_stream_rate_pct"], diagnostics["valid_tpot_requests"],
           diagnostics["valid_itl_requests"]]

    match = re.search(r"\d{4}-\d{2}-\d{2}T\d{4,6}", runId)
    testRunTimestamp = match.group(0) if match else runId
    csv_filename = f"{runId}_rundata.csv"

    df_out = pd.DataFrame([row], columns=header)
    file_exists = os.path.isfile(csv_filename)
    df_out.to_csv(csv_filename, mode="a", header=not file_exists, index=False)

    # 1. Generate Metadata once for the entire batch
    metadata = getMetaData(batch_prefix, testRunTimestamp, config)
    metadata_filename = f"{batch_prefix}_metadata.json"

    if not os.path.exists(metadata_filename):
        with open(metadata_filename, "w", encoding="utf-8") as f:
            json.dump(
                metadata,
                f,
                separators=(",", ":"),
                ensure_ascii=False
            )
        print(f"Metadata file created → {metadata_filename}\n")

    else:
        print(f"Metadata already exists. Skipping new creation → {metadata_filename}\n")

def aggregate_multiple_runs_per_concurrency(base_run_prefix: str, bucketName: str, mock_run, expected_runs: int = 5):
    for run_num in range(1, expected_runs + 1):
        runId = f"{base_run_prefix}-{run_num}"
        csv_filename = f"{runId}_rundata.csv"
        try:
            upload_to_s3(csv_filename, bucketName, f"runs/{csv_filename}", mock_run)
            print(f"Runs uploaded to S3 Bucket: {bucketName} runs/{csv_filename}")
        except Exception:
            print(f"Runs failed to upload to S3 Bucket: {bucketName} runs/{csv_filename}")

    metadata_filename = f"{base_run_prefix}_metadata.json"
    try:
        upload_to_s3(metadata_filename, bucketName, f"summary/metadata/{metadata_filename}", mock_run)
        print(f"Metadata uploaded to S3 Bucket: {bucketName} summary/metadata/{metadata_filename}")
    except Exception:
        print(f"Metadata failed to upload to S3 Bucket: {bucketName} summary/metadata/{metadata_filename}")

    pattern = f"{base_run_prefix}-*_rundata.csv"
    files = sorted(glob.glob(pattern))
    if not files:
        print("No run files found for aggregation.")
        return
    dfs = [pd.read_csv(f) for f in files]
    combined = pd.concat(dfs, ignore_index=True)
    numeric_cols = [col for col in combined.select_dtypes(include="number").columns.tolist() if col != "concurrency"]
    grouped_mean = combined.groupby("concurrency", as_index=False)[numeric_cols].mean()
    grouped_mean.insert(0, "run_id", base_run_prefix)

    aggregate_filename = f"{base_run_prefix}_averaged.csv"
    grouped_mean.to_csv(aggregate_filename, index=False)
    print(f"Aggregate CSV generated: {aggregate_filename}")

    try:
        upload_to_s3(aggregate_filename, bucketName,  f"summary/averaged/{aggregate_filename}", mock_run)
        print(f"Aggregate CSV uploaded to S3 Bucket: {bucketName} summary/averaged/{aggregate_filename}")
    except Exception:
        print(f"Aggregate CSV failed to upload to S3 Bucket: {bucketName} summary/averaged/{aggregate_filename}")
        pass

def generate_insights_from_aggregate(
    base_run_prefix: str,
    bucketName: str,
    mock_run,
    sla_ttft_ms: float = 5000,
    instability_threshold: float = 0.15
):
    agg_filename = f"{base_run_prefix}_averaged.csv"
    df = pd.read_csv(agg_filename)

    df = df.sort_values("concurrency").reset_index(drop=True)

    insights_rows = []

    prev_rps = None
    max_efficiency = 0
    optimal_concurrency = None

    for i, row in df.iterrows():
        c = row["concurrency"]
        rps = row.get("requests_per_sec", 0)
        ttft = row.get("ttft_avg_ms", 0)
        energy_kwh = row.get("gpu_energy_kwh", 0)
        tokens_sec = row.get("output_tokens_per_sec", 0)

        # ---------------- Scaling efficiency ----------------
        if prev_rps is None:
            scaling_efficiency = 1.0
        else:
            scaling_efficiency = rps / prev_rps if prev_rps > 0 else 0

        prev_rps = rps

        # ---------------- SLA violation ----------------
        sla_violation = int(ttft > sla_ttft_ms)

        # ---------------- Tokens per watt ----------------
        energy_wh = energy_kwh * 1000
        tokens_per_watt = tokens_sec / energy_wh if energy_wh > 0 else 0

        if tokens_per_watt > max_efficiency:
            max_efficiency = tokens_per_watt
            optimal_concurrency = c

        insights_rows.append({
            "concurrency": c,
            "rps": rps,
            "scaling_efficiency": scaling_efficiency,
            "ttft_avg_ms": ttft,
            "sla_violation_flag": sla_violation,
            "tokens_per_watt": tokens_per_watt
        })

    insights_df = pd.DataFrame(insights_rows)

    # -----------------------------
    # Instability Detection
    # -----------------------------
    insights_df["rps_std_pct"] = (
        insights_df["rps"].pct_change().abs()
    )

    insights_df["unstable_flag"] = (
        insights_df["rps_std_pct"] > instability_threshold
    ).astype(int)

    # -----------------------------
    # Knee Detection
    # -----------------------------
    knee_point = None
    for _, row in insights_df.iterrows():
        if row["scaling_efficiency"] < 1.1:
            knee_point = row["concurrency"]
            break

    # -----------------------------
    # Breaking Point Detection
    # -----------------------------
    df["rps_delta"] = df["requests_per_sec"].diff()
    df["ttft_delta"] = df["ttft_avg_ms"].diff()

    breaking_point = None
    for _, row in df.iterrows():
        if pd.notna(row["rps_delta"]) and pd.notna(row["ttft_delta"]):
            if row["rps_delta"] < 0.05 and row["ttft_delta"] > 500:
                breaking_point = row["concurrency"]
                break

    # -----------------------------
    # Global Summary Metrics
    # -----------------------------
    rps_mean = insights_df["rps"].mean()

    summary_row = {
        "concurrency": "GLOBAL_SUMMARY",
        "rps": "",
        "scaling_efficiency": "",
        "ttft_avg_ms": "",
        "sla_violation_flag": "",
        "tokens_per_watt": "",
        "rps_std_pct": "",
        "unstable_flag": "",
        "optimal_concurrency_by_efficiency": optimal_concurrency,
        "knee_concurrency": knee_point,
        "projected_breaking_point": breaking_point,
        "rps_mean": rps_mean
    }

    insights_df["optimal_concurrency_by_efficiency"] = ""
    insights_df["knee_concurrency"] = ""
    insights_df["projected_breaking_point"] = ""
    insights_df["rps_mean"] = ""

    insights_df = pd.concat([insights_df, pd.DataFrame([summary_row])], ignore_index=True)
    insights_filename = f"{base_run_prefix}_insights.csv"
    insights_df.to_csv(insights_filename, index=False)

    print(f"Insights generated → {insights_filename}")

    # Upload to S3
    upload_to_s3(insights_filename, bucketName, f"summary/insights/{insights_filename}", mock_run)
    print(f"Insights file uploaded to S3 Bucket: {bucketName} summary/insights/{insights_filename}")


def move_batch_artifacts(batch_prefix: str, base_results_dir: str = "results-steady") -> List[Path]:
    current_dir = Path(".")
    results_dir = Path(base_results_dir)
    
    # Create the target subfolder: e.g., results-steady/vllm-ngpu-p-2026-02-25T0051
    destination_dir = results_dir / batch_prefix
    destination_dir.mkdir(parents=True, exist_ok=True)
    
    pattern = f"{batch_prefix}*"
    
    # 1. Grab CSVs and Metadata from the root directory
    root_files = list(current_dir.glob(pattern))
    
    # 2. Grab the JSONs that were saved directly into the results directory
    result_files = list(results_dir.glob(pattern))
    
    # Combine the lists
    all_files = root_files + result_files
    moved_files = []
    
    for file_path in all_files:
        # is_file() prevents it from trying to move the destination folder into itself
        if file_path.is_file():
            destination = destination_dir / file_path.name
            os.replace(file_path, destination)
            moved_files.append(destination)
    return moved_files
