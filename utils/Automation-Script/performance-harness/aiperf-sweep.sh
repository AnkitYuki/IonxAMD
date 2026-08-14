#!/bin/bash
#
# aiperf-sweep.sh -- AIPerf performance sweep + report for a served vLLM model.
#
# Runs an optional warmup, then a concurrency sweep against an OpenAI-compatible
# /v1/chat/completions endpoint, consolidates the per-concurrency AIPerf CSVs into
# a single averaged report, stamps run metadata, and (optionally) publishes to S3.
#
# This is the self-contained performance twin of quality-harness. Every parameter
# is overridable by environment variable so perf_bootstrap.sh (or a caller) can
# drive a full sweep or a short smoke run without editing this file.
#
# Endpoint defaults to the Cogniware gateway on :8000 (auth-gated -- set
# PERF_API_KEY). Do not target the raw vLLM on :8001 directly.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ----------------------------- configuration -----------------------------
MODEL_NAME="${PERF_MODEL_HF:-meta-llama/Llama-3.3-70B-Instruct}"   # HF id (tokenizer)
SERVED_NAME="${PERF_SERVED_NAME:-llama-3.3-70b-instruct}"          # --served-model-name
HOST="${PERF_HOST:-localhost}"
PORT="${PERF_PORT:-8000}"
URL="${PERF_URL:-http://${HOST}:${PORT}}"
API_KEY="${PERF_API_KEY:-}"

ISL="${PERF_ISL:-1000}"
OSL="${PERF_OSL:-1000}"

PHASE_DURATION="${PERF_PHASE_DURATION:-180}"
WARMUP_DURATION="${PERF_WARMUP_DURATION:-180}"
COOLDOWN="${PERF_COOLDOWN:-5}"
PREFIX="${PERF_PREFIX:-cw-ngpu-p}"

DO_WARMUP="${PERF_WARMUP:-1}"
WARMUP_CONCURRENCY="${PERF_WARMUP_CONCURRENCY:-256}"

# space-separated list; override for smoke runs, e.g. PERF_CONCURRENCIES="1 2 4"
read -r -a CONCURRENCIES <<< "${PERF_CONCURRENCIES:-32 64 128 256 512 1024 2048}"

# where artifacts + reports land (kept out of the repo tree by default)
OUTDIR="${PERF_OUTPUT_DIR:-$SCRIPT_DIR/results}"
METADATA_FILE="${PERF_METADATA_FILE:-$SCRIPT_DIR/__METADATA__.json}"

PUBLISH="${PERF_PUBLISH:-none}"   # "s3" to upload, anything else to skip

# ------------------------- custom dataset toggle -------------------------
# USE_CUSTOM_DATASET=1 -> feed a pre-generated config-aware KV/prefix dataset for
#                         both the warmup (prefix first-touch) and measured loop.
# USE_CUSTOM_DATASET=0 -> synthetic ISL/OSL behavior (default, fully self-contained).
USE_CUSTOM_DATASET="${USE_CUSTOM_DATASET:-0}"
CUSTOM_DATASET="${CUSTOM_DATASET:-}"
CUSTOM_WARMUP="${CUSTOM_WARMUP:-${CUSTOM_DATASET%.jsonl}.warmup.jsonl}"

if [ "$USE_CUSTOM_DATASET" = "1" ]; then
    [ -f "$CUSTOM_DATASET" ] || { echo "ERROR: dataset not found: $CUSTOM_DATASET"; exit 1; }
    [ -f "$CUSTOM_WARMUP" ]  || { echo "ERROR: warmup not found: $CUSTOM_WARMUP (regenerate with emit-warmup on)"; exit 1; }
    WARMUP_SRC=(--input-file "$CUSTOM_WARMUP"  --custom-dataset-type single_turn)
    MEASURE_SRC=(--input-file "$CUSTOM_DATASET" --custom-dataset-type single_turn)
    echo "CUSTOM DATASET ON: warmup=$CUSTOM_WARMUP  measure=$CUSTOM_DATASET"
else
    WARMUP_SRC=(--synthetic-input-tokens-mean "$ISL" --synthetic-input-tokens-stddev 0 \
                --output-tokens-mean "$OSL" --output-tokens-stddev 0)
    MEASURE_SRC=("${WARMUP_SRC[@]}")
fi

# only send an Authorization header when a key is actually configured
API_ARGS=()
[ -n "$API_KEY" ] && API_ARGS=(--api-key "$API_KEY")

if ! command -v aiperf >/dev/null 2>&1; then
    echo "ERROR: 'aiperf' not on PATH. Run: ./perf_bootstrap.sh --stage setup (or 'all')."
    exit 127
fi

RUN_ID="${PREFIX}-$(date +%Y-%m-%dT%H%M)"
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | sed 's/\//_/g')
ARTIFACT_BASE="$OUTDIR/benchmarks_current_run"
SUMMARY_FILE="$OUTDIR/summary_${SAFE_MODEL_NAME}_$(date +%Y%m%d_%H%M%S).csv"

rm -rf "$ARTIFACT_BASE"
mkdir -p "$ARTIFACT_BASE"

echo "=================================================================="
echo " AIPerf sweep"
echo "   endpoint     : $URL   (model: $SERVED_NAME)"
echo "   auth         : $([ -n "$API_KEY" ] && echo 'api-key set' || echo 'none (keyless)')"
echo "   concurrencies: ${CONCURRENCIES[*]}"
echo "   phase/warmup : ${PHASE_DURATION}s / $([ "$DO_WARMUP" = 1 ] && echo "${WARMUP_DURATION}s @c${WARMUP_CONCURRENCY}" || echo off)"
echo "   dataset      : $([ "$USE_CUSTOM_DATASET" = 1 ] && echo custom || echo "synthetic ${ISL}/${OSL}")"
echo "   output       : $OUTDIR"
echo "=================================================================="

# ----------------------------- warmup leg -----------------------------
if [ "$DO_WARMUP" = "1" ]; then
    echo "----- WARMUP  (concurrency $WARMUP_CONCURRENCY, ${WARMUP_DURATION}s) -----"
    aiperf profile \
        --model "$SERVED_NAME" \
        "${API_ARGS[@]}" \
        --endpoint-type chat \
        --endpoint /v1/chat/completions \
        --streaming \
        --no-server-metrics \
        --tokenizer "$MODEL_NAME" \
        "${WARMUP_SRC[@]}" \
        --use-legacy-max-tokens \
        --extra-inputs max_tokens:"$OSL" \
        --extra-inputs min_tokens:"$OSL" \
        --extra-inputs ignore_eos:true \
        --extra-inputs temperature:0 \
        --extra-inputs top_p:1 \
        --url "$URL" \
        --concurrency "$WARMUP_CONCURRENCY" \
        --benchmark-duration "$WARMUP_DURATION" \
        --random-seed 42 \
        --artifact-dir "$ARTIFACT_BASE/warmup" \
        || echo "WARN: warmup leg returned non-zero (continuing to measured sweep)"
fi

# --------------------------- measured sweep ---------------------------
for c in "${CONCURRENCIES[@]}"; do
    echo "------------------------------------------------"
    echo " Running Benchmark: Concurrency $c"
    echo "------------------------------------------------"
    RUN_DIR="$ARTIFACT_BASE/concurrency_$c"
    mkdir -p "$RUN_DIR"

    aiperf profile \
        --model "$SERVED_NAME" \
        "${API_ARGS[@]}" \
        --endpoint-type chat \
        --endpoint /v1/chat/completions \
        --streaming \
        --no-server-metrics \
        --tokenizer "$MODEL_NAME" \
        "${MEASURE_SRC[@]}" \
        --use-legacy-max-tokens \
        --extra-inputs max_tokens:"$OSL" \
        --extra-inputs min_tokens:"$OSL" \
        --extra-inputs ignore_eos:true \
        --extra-inputs temperature:0 \
        --extra-inputs top_p:1 \
        --url "$URL" \
        --concurrency "$c" \
        --benchmark-duration "$PHASE_DURATION" \
        --random-seed 42 \
        --artifact-dir "$RUN_DIR" \
        || echo "WARN: concurrency $c returned non-zero (continuing)"

    sleep "$COOLDOWN"
done

# ---------------------- consolidate + report ----------------------
echo "Filtering metrics and creating $SUMMARY_FILE ..."
RUN_ID="$RUN_ID" ARTIFACT_BASE="$ARTIFACT_BASE" SUMMARY_FILE="$SUMMARY_FILE" \
OUTDIR="$OUTDIR" METADATA_FILE="$METADATA_FILE" python3 <<'EOF'
import pandas as pd
import glob
import os
import json
from datetime import datetime

run_id_val   = os.environ["RUN_ID"]
artifact_base = os.environ["ARTIFACT_BASE"]
summary_file  = os.environ["SUMMARY_FILE"]
outdir        = os.environ["OUTDIR"]
metadata_file = os.environ["METADATA_FILE"]

now = datetime.now()
test_run_timestamp = now.strftime("%Y-%m-%d %H:%M:%S")

# --- PART A: stamp __METADATA__.json for this run ---
if os.path.exists(metadata_file):
    try:
        with open(metadata_file) as f:
            metadata = json.load(f)
        metadata['run_id'] = run_id_val
        metadata['testRunTimestamp'] = test_run_timestamp
        with open(os.path.join(outdir, f"{run_id_val}_metadata.json"), 'w') as f:
            json.dump(metadata, f)
        print(f"Updated metadata saved to: {run_id_val}_metadata.json")
    except Exception as e:
        print(f"Error updating metadata: {e}")

all_files = glob.glob(os.path.join(artifact_base, "**/profile_export_aiperf.csv"), recursive=True)
# warmup leg is not a measured point -- exclude it from the report
all_files = [f for f in all_files if os.sep + "warmup" + os.sep not in f]

requested_cols = [
    'run_id', 'concurrency','total_requests','total_duration_sec','requests_per_sec','success_rate',
    'total_input_tokens','input_tokens_per_request','input_tokens_per_sec',
    'total_output_tokens','output_tokens_per_request','output_tokens_per_sec',
    'e2e_latency_avg_ms','e2e_latency_p50_ms','e2e_latency_p90_ms','e2e_latency_p95_ms','e2e_latency_p99_ms',
    'tpot_avg_ms','tpot_p50_ms','tpot_p90_ms','tpot_p95_ms','tpot_p99_ms',
    'ttft_avg_ms','ttft_p50_ms','ttft_p90_ms','ttft_p95_ms','ttft_p99_ms',
    'inter_token_latency_avg_ms','inter_token_latency_p50_ms','inter_token_latency_p90_ms','inter_token_latency_p95_ms','inter_token_latency_p99_ms',
    'gpu_avg_power_w','gpu_max_power_w','gpu_avg_util_pct','gpu_sm_util','gpu_hbm_util',
    'gpu_energy_kwh','gpu_sm_clock_mhz','gpu_mem_clock_mhz','gpu_pcie_tx_kbps','gpu_pcie_rx_kbps',
    'gpu_energy_cost($)','cost_per_million_tokens($)','usage_coverage_pct','clean_response_rate_pct',
    'semantic_success_rate_pct','buffered_stream_rate_pct','valid_tpot_requests','valid_itl_requests', 'error_requests']

rows = []
for file in all_files:
    data = {c: None for c in requested_cols}
    data['run_id'] = run_id_val
    try:
        folder_name = os.path.dirname(file).split(os.sep)[-1]
        data['concurrency'] = int(folder_name.replace('concurrency_', ''))

        with open(file) as f:
            for line in f:
                p = [parts.strip() for parts in line.split(',')]
                if len(p) < 2:
                    continue
                label = p[0]

                # Statistical Mapping (Indices: avg=1, p50=9, p90=11, p95=12, p99=13)
                if label == 'Request Latency (ms)':
                    data['e2e_latency_avg_ms'], data['e2e_latency_p50_ms'], data['e2e_latency_p90_ms'], data['e2e_latency_p95_ms'], data['e2e_latency_p99_ms'] = p[1], p[9], p[11], p[12], p[13]
                elif label == 'Input Sequence Length (tokens)':
                    data['input_tokens_per_request'] = p[1]
                elif label == 'Output Sequence Length (tokens)':
                    data['output_tokens_per_request'] = p[1]
                # AIPerf's "Inter Token Latency" metric is the TPOT calculation, so map it to the
                # TPOT columns. The true ITL columns are left empty -- AIPerf exposes no matching
                # per-token metric.
                elif label == 'Time to First Token (ms)':
                    data['ttft_avg_ms'], data['ttft_p50_ms'], data['ttft_p90_ms'], data['ttft_p95_ms'], data['ttft_p99_ms'] = p[1], p[9], p[11], p[12], p[13]
                elif label == 'Inter Token Latency (ms)':
                    data['tpot_avg_ms'], data['tpot_p50_ms'], data['tpot_p90_ms'], data['tpot_p95_ms'], data['tpot_p99_ms'] = p[1], p[9], p[11], p[12], p[13]

                # Summary Mapping
                elif label == 'Request Count': data['total_requests'] = p[1]
                elif label == 'Benchmark Duration (sec)': data['total_duration_sec'] = p[1]
                elif label == 'Request Throughput (requests/sec)': data['requests_per_sec'] = p[1]
                elif label == 'Total Usage Prompt Tokens (tokens)': data['total_input_tokens'] = p[1]
                elif label == 'Total Usage Completion Tokens (tokens)': data['total_output_tokens'] = p[1]
                elif label == 'Output Token Throughput (tokens/sec)': data['output_tokens_per_sec'] = p[1]
                elif label == 'Error Request Count': data['error_requests'] = p[1]

                # GPU / Telemetry (only present when --gpu-telemetry is enabled)
                elif len(p) > 7:
                    gpu_label = p[4]
                    if 'Power Usage' in gpu_label: data['gpu_avg_power_w'], data['gpu_max_power_w'] = p[5], p[7]
                    elif 'GPU Utilization' in gpu_label: data['gpu_avg_util_pct'] = p[5]
                    elif 'HBM Utilization' in gpu_label: data['gpu_hbm_util'] = p[5]

        rows.append(data)
    except Exception as e:
        print(f"Error parsing {file}: {e}")

if rows:
    final_df = pd.DataFrame(rows)
    for col in requested_cols:
        if col != 'run_id':
            final_df[col] = pd.to_numeric(final_df[col], errors='coerce')

    # AIPerf has no success-rate metric, so derive it. 'Request Count' counts only valid
    # requests; 'Error Request Count' is ERROR_ONLY (row omitted on a clean run, so a missing
    # value means zero errors). Left blank when a concurrency completed nothing.
    final_df['error_requests'] = final_df['error_requests'].fillna(0)
    attempted = final_df['total_requests'] + final_df['error_requests']
    final_df['success_rate'] = (100.0 * final_df['total_requests'] / attempted).where(attempted > 0)

    if 'total_duration_sec' in final_df:
        if 'total_input_tokens' in final_df:
            final_df['input_tokens_per_sec'] = final_df['total_input_tokens'] / final_df['total_duration_sec']
        if 'total_output_tokens' in final_df and final_df['output_tokens_per_sec'].isna().any():
            final_df['output_tokens_per_sec'] = final_df['total_output_tokens'] / final_df['total_duration_sec']

    final_df = final_df.sort_values('concurrency').round(2)
    final_df[requested_cols].to_csv(summary_file, index=False)

    console_cols_map = {
        'run_id': 'run_id', 'concurrency': 'c', 'total_requests': 'reqs',
        'input_tokens_per_request': 'in_size', 'output_tokens_per_request': 'out_size',
        'output_tokens_per_sec': 'out_tps', 'e2e_latency_avg_ms': 'e2e_avg',
        'ttft_avg_ms': 'ttft_avg', 'tpot_avg_ms': 'tpot_avg',
        'error_requests': 'errs', 'success_rate': 'succ%',
        'inter_token_latency_avg_ms': 'itl_avg',
    }
    available_cols = [c for c in console_cols_map if c in final_df.columns]
    averaged_df = final_df[available_cols].rename(columns=console_cols_map)
    averaged_filename = os.path.join(outdir, f"{run_id_val}_averaged.csv")
    averaged_df.to_csv(averaged_filename, index=False)

    print(f"\nFull Results saved to: {summary_file}")
    print(f"Averaged Report saved to: {averaged_filename}")
    print("\n--- Benchmark Summary (Averages) ---")
    print(averaged_df.to_string(index=False))
else:
    print("No data processed.")
EOF

# rename the full summary to the canonical averaged name (matches downstream tooling)
AVG_CONSOLE="$OUTDIR/${RUN_ID}_averaged.csv"
if [ -f "$AVG_CONSOLE" ]; then
    cp "$AVG_CONSOLE" "$OUTDIR/${RUN_ID}_averaged_console.csv"
fi
[ -f "$SUMMARY_FILE" ] && mv "$SUMMARY_FILE" "$OUTDIR/${RUN_ID}_averaged.csv"

# ------------------------------ publish ------------------------------
if [ "$PUBLISH" = "s3" ]; then
    echo "${RUN_ID}_metadata.json and ${RUN_ID}_averaged.csv uploading to S3"
    ( cd "$OUTDIR" && python3 "$SCRIPT_DIR/uploads3.py" "${RUN_ID}" ) \
        || echo "WARN: S3 upload failed/skipped (need boto3 + AWS credentials)"
else
    echo "Publish disabled (PERF_PUBLISH=$PUBLISH). Reports are in: $OUTDIR"
fi

echo "RUN_ID=$RUN_ID"
