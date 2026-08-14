#/bin/bash

# 1. Configuration
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN in your shell}"
MODEL_NAME="RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic"
#MODEL_NAME="meta-llama/Llama-3.3-70B-Instruct"
#MODEL_NAME="llama-3.3-70b-instruct"
#SERVED_NAME="meta-llama/Llama-3.3-70B-Instruct"
SERVED_NAME="llama-3.3-70b-spec"

#CONCURRENCIES_WARMUP=(256)
#CONCURRENCIES=(64 128 256 384 512 640 768 896 1024 1152 1280 1408)
#CONCURRENCIES=(1 2 4 8 16 32 64 128 256 384 512 640 768 896 1024 1152 1280 1408 1536 1664 1792 1920 2048)
#CONCURRENCIES=(16 32 64 128 256 384 512 640 768 896 1024 1152 1280 1408 1536 1664 1792 1920 2048)
#CONCURRENCIES=(32 64 128 256 512 768 1024 1536 2048)
CONCURRENCIES=(8 16 32 64 128 256 512)
#CONCURRENCIES=(8)

ISL=
OSL=1000

# ================= CUSTOM DATASET TOGGLE (single flag) =================
# USE_CUSTOM_DATASET=1  -> feed the generated custom-datasets file (config-aware KV/prefix dataset)
#                          for BOTH the warmup leg (prefix first-touch) and the measured loop.
#                          Default = chat-master: a customer-support chat mimic that reports ISL ~1000
#                          tok/req (matches the synthetic ISL=1000 baseline on CogniScore).
# USE_CUSTOM_DATASET=0  -> original synthetic ISL/OSL behavior, unchanged.
# The generator + all dataset params live in ../custom-datasets/gen_rag_kv_dataset.py (edit there,
# rerun make_chat-master.sh / make_chatbot.sh). OSL is still governed by the max_tokens/min_tokens
# extra-inputs below; ISL comes from the file when custom is on.
# NOTE: the .jsonl datasets are git-ignored (large, regenerable). If CUSTOM_DATASET is missing,
# regenerate it:  (cd ../custom-datasets && ./make_chat-master.sh)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USE_CUSTOM_DATASET=${USE_CUSTOM_DATASET:-1}
CUSTOM_DATASET="${CUSTOM_DATASET:-/mnt/nvme10/ankit-cogniware/cw-eval/custom-datasets/datasets/sd-mixed-30-1000.jsonl}"
#CUSTOM_DATASET="${CUSTOM_DATASET:-$SCRIPT_DIR/../custom-datasets/datasets/chat-master-8xh200.jsonl}"
CUSTOM_WARMUP="${CUSTOM_WARMUP:-${CUSTOM_DATASET%.jsonl}.warmup.jsonl}"

if [ "$USE_CUSTOM_DATASET" = "1" ]; then
    [ -f "$CUSTOM_DATASET" ] || { echo "ERROR: dataset not found: $CUSTOM_DATASET"; echo "  (datasets are git-ignored; regenerate: cd $SCRIPT_DIR/../custom-datasets && ./make_chat-master.sh)"; exit 1; }
    [ -f "$CUSTOM_WARMUP" ]  || { echo "ERROR: warmup not found: $CUSTOM_WARMUP (regenerate: cd $SCRIPT_DIR/../custom-datasets && ./make_chat-master.sh)"; exit 1; }
    WARMUP_SRC=(--input-file "$CUSTOM_WARMUP"  --custom-dataset-type single_turn)
    MEASURE_SRC=(--input-file "$CUSTOM_DATASET" --custom-dataset-type single_turn)
    echo "CUSTOM DATASET ON: warmup=$CUSTOM_WARMUP  measure=$CUSTOM_DATASET"
else
    WARMUP_SRC=(--synthetic-input-tokens-mean "$ISL" --synthetic-input-tokens-stddev 0 \
                --output-tokens-mean "$OSL" --output-tokens-stddev 0)
    MEASURE_SRC=("${WARMUP_SRC[@]}")
fi

URL=http://localhost:8000
PHASE_DURATION=180
COOLDOWN=600
PREFIX="cw-ngpu-p"

RUN_ID="${PREFIX}-$(date +%Y-%m-%dT%H%M)"

SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | sed 's/\//_/g')
ARTIFACT_BASE="./benchmarks_current_run"
SUMMARY_FILE="summary_${SAFE_MODEL_NAME}_$(date +%Y%m%d_%H%M%S).csv"

rm -rf "$ARTIFACT_BASE"
mkdir -p "$ARTIFACT_BASE"

#
#   --server-metrics $URL/metrics # if needed, server stats
#   --gpu-telemetry               # if needed, gpu telemetrics
#   --concurrency-ramp-duration 30

# 2. ==============WARMUP RUN=========================

    aiperf profile \
    --model $SERVED_NAME \
    --api-key "$CW_LOADTEST_API_KEY" \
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
    --url $URL \
    --concurrency 16 \
    --request-count 256 \
    --random-seed 42

#
# 3. Run the Loop
for c in "${CONCURRENCIES[@]}"; do
    echo "------------------------------------------------"
    echo " Running Benchmark: Concurrency $c"
    echo "------------------------------------------------"
    RUN_DIR="$ARTIFACT_BASE/concurrency_$c"
    mkdir -p "$RUN_DIR"

    aiperf profile \
    --model $SERVED_NAME \
    --api-key "$CW_LOADTEST_API_KEY" \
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
    --url $URL \
    --concurrency "$c" \
    --request-count 512 \
    --random-seed 42 \
    --request-rate-mode poisson \
    --request-rate 200 \
    --artifact-dir "$RUN_DIR"
:
    sleep $COOLDOWN
done

# 4. Refactored Filter and Consolidate
echo "Filtering metrics and creating $SUMMARY_FILE..."
python3 <<EOF
import pandas as pd
import glob
import os
import json
from datetime import datetime

# Setup Run ID and Timestamps
#batch_time = datetime.now().strftime("%Y-%m-%dT%H%M")
#run_id_val = f"$PREFIX-{batch_time}"
run_id_val  = f"$RUN_ID"
now = datetime.now()
# Reconstruct the precise timestamp for the metadata (YYYY-MM-DD HH:MM:SS)
test_run_timestamp = now.strftime("%Y-%m-%d %H:%M:%S")

# --- PART A: Update __METADATA__.json ---
metadata_file = "__METADATA__.json"
if os.path.exists(metadata_file):
    try:
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)

        metadata['run_id'] = run_id_val
        metadata['testRunTimestamp'] = test_run_timestamp

        # Save updated metadata to the final destination
        with open(f"{run_id_val}_metadata.json", 'w') as f:
#            json.dump(metadata, f, indent=4)
            json.dump(metadata, f)
        print(f"Updated metadata saved to: {run_id_val}_metadata.json")
    except Exception as e:
        print(f"Error updating metadata: {e}")


all_files = glob.glob("$ARTIFACT_BASE/**/profile_export_aiperf.csv", recursive=True)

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
        folder_name = os.path.dirname(file).split('/')[-1]
        data['concurrency'] = int(folder_name.replace('concurrency_', ''))

        with open(file, 'r') as f:
            for line in f:
                p = [parts.strip() for parts in line.split(',')]
                if len(p) < 2: continue
                label = p[0]

                # Statistical Mapping (Indices: avg=1, p50=9, p90=11, p95=12, p99=13)
                if label == 'Request Latency (ms)':
                    data['e2e_latency_avg_ms'], data['e2e_latency_p50_ms'], data['e2e_latency_p90_ms'], data['e2e_latency_p95_ms'], data['e2e_latency_p99_ms'] = p[1], p[9], p[11], p[12], p[13]
                elif label == 'Input Sequence Length (tokens)':
                    data['input_tokens_per_request'] = p[1]
                elif label == 'Output Sequence Length (tokens)':
                    data['output_tokens_per_request'] = p[1]
                # AIPerf's "Inter Token Latency" metric is actually the TPOT calculation, so map it
                # to the TPOT columns. The true ITL columns (inter_token_latency_*) are intentionally
                # left empty -- AIPerf exposes no matching per-token metric. (AIPerf's "Inter Chunk
                # Latency" is the inter-chunk figure and is no longer consumed here.)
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

                # GPU / Telemetry (not working right now)
#                elif 'Power Usage' in label: data['gpu_avg_power_w'], data['gpu_max_power_w'] = p[1], p[3]
#                elif 'GPU Utilization' in label: data['gpu_avg_util_pct'] = p[1]
#                elif 'HBM Utilization' in label: data['gpu_hbm_util'] = p[1]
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
    # requests and 'Error Request Count' is ERROR_ONLY -- the row is omitted entirely on a
    # clean run, so a missing value means zero errors, not unknown. Left blank when a
    # concurrency level completed nothing, so 0%-of-nothing is not reported as a real 0%.
    final_df['error_requests'] = final_df['error_requests'].fillna(0)
    attempted = final_df['total_requests'] + final_df['error_requests']
    final_df['success_rate'] = (100.0 * final_df['total_requests'] / attempted).where(attempted > 0)

    # Ensure throughputs are calculated
    if 'total_duration_sec' in final_df:
        if 'total_input_tokens' in final_df:
            final_df['input_tokens_per_sec'] = final_df['total_input_tokens'] / final_df['total_duration_sec']
        if 'total_output_tokens' in final_df and final_df['output_tokens_per_sec'].isna().any():
            final_df['output_tokens_per_sec'] = final_df['total_output_tokens'] / final_df['total_duration_sec']

    final_df = final_df.sort_values('concurrency').round(2)

    # 1. Save ALL 49 columns to CSV (Original Headers)
    final_df[requested_cols].to_csv("$SUMMARY_FILE", index=False)

    # 2. Prepare Slim Console View / Averaged Report
    console_cols_map = {
        'run_id': 'run_id',
        'concurrency': 'c',
        'total_requests': 'reqs',
        'input_tokens_per_request': 'in_size',
        'output_tokens_per_request': 'out_size',
        'output_tokens_per_sec': 'out_tps',
        'e2e_latency_avg_ms': 'e2e_avg',
        'ttft_avg_ms': 'ttft_avg',
        'tpot_avg_ms': 'tpot_avg',
        'error_requests': 'errs',
        'success_rate': 'succ%',
        'inter_token_latency_avg_ms': 'itl_avg'
    }

    # Select available columns and rename
    available_cols = [c for c in console_cols_map.keys() if c in final_df.columns]
    averaged_df = final_df[available_cols].rename(columns=console_cols_map)

    # 3. Save the "Averaged" CSV
    averaged_filename = f"{run_id_val}_averaged.csv"
    averaged_df.to_csv(averaged_filename, index=False)

    print(f"\n✅ Full Results saved to: $SUMMARY_FILE")
    print(f"✅ Averaged Report saved to: {averaged_filename}")
    print("\n--- Benchmark Summary (Averages) ---")
    print(averaged_df.to_string(index=False))
else:
    print("❌ No data processed.")
EOF

# ###cp __METADATA__.json "${RUN_ID}_metadata.json"

cp "${RUN_ID}_averaged.csv" "${RUN_ID}_averaged_console.csv"

mv $SUMMARY_FILE "${RUN_ID}_averaged.csv"

echo "${RUN_ID}_metadata.json and ${RUN_ID}_averaged.csv uploading to S3"

sudo python3 uploads3.py "${RUN_ID}"
