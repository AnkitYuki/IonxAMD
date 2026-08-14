#!/usr/bin/env bash
#
# deploy_vllm.sh
#
# Cogniware vLLM bring-up automation.
#
# Pipeline:
#   1. Validate CUDA version (12.8 - 13.3)
#   2. Validate Phase 1 prerequisites (docker, compose, nvidia-ctk, curl, GPUs)
#   3. Validate HF_TOKEN
#   4. Validate docker can pull vllm/vllm-openai:v0.19.1
#   5. Detect GPU type + count
#   6. Resolve TP/DP profile (standard 8x profile, or default TP=N/DP=1)
#   7. Generate runtime env file for docker compose
#   8. Launch vLLM via docker compose
#   9. Wait for health validation (HTTP 200 on /health)
#  10. Fail safely on: model download failure, NCCL failure, health
#      timeout, or container startup failure
#  11. Log every action clearly
#
# Philosophy: Detect -> Validate -> Decide -> Launch. Never assume.
# Never silently overwrite an existing working configuration.
#
# This script does NOT run any benchmark harness. It only brings
# vLLM up to a verified-healthy state. See "EXTENSION POINT" comments
# near the bottom for where Performance (Shockwave/AIPerf) and
# Quality (GenAI EvalQ) harnesses plug in later.
#
# Exit codes:
#   0  success - vLLM is healthy
#   1  validation failure (CUDA / Phase 1 / HF_TOKEN / image pull)
#   2  model download failure detected in container logs
#   3  NCCL failure detected in container logs
#   4  health endpoint never became healthy (timeout)
#   5  container failed to start / exited unexpectedly
#   6  unsupported or undetectable GPU configuration
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./lib/gpu_profiles.sh
source "${SCRIPT_DIR}/lib/gpu_profiles.sh"

COMPOSE_FILE="${SCRIPT_DIR}/docker-compose.vllm.yml"
ENV_FILE_OUT="${SCRIPT_DIR}/.env.cogniware-vllm"
STATE_DIR="/var/lib/cogniware-vllm-deploy"
LOG_DIR="${STATE_DIR}/logs"
LOG_FILE="${LOG_DIR}/deploy_$(date +%Y%m%dT%H%M%S).log"

IMAGE="vllm/vllm-openai:v0.19.1"
GPU_TEST_IMAGE="nvidia/cuda:12.8.0-base-ubuntu22.04"
SERVICE_NAME="cogniware-inference-service"
HEALTH_URL="http://localhost:8000/health"

CUDA_MIN="12.8"
CUDA_MAX="13.3"

# Production defaults for the single-model vLLM bring-up path. These are
# intentionally optimized for throughput while leaving the operator a simple
# recovery path when startup fails.
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.90}"
VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-32768}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-64}"
VLLM_KV_CACHE_DTYPE="${VLLM_KV_CACHE_DTYPE:-fp8}"

# Rough per-replica VRAM requirement for Llama-3.3-70B-Instruct in
# bf16 plus KV cache / activation overhead. This is a heuristic
# safety check, not an exact bound — it exists so undersized
# configs (e.g. 1x H100) fail with a clear warning instead of a
# confusing CUDA OOM three minutes into model loading.
MIN_VRAM_GB_FOR_MODEL=150
H100_VRAM_GB=80
H200_VRAM_GB=141

DRY_RUN=0
CHECK_ONLY=0
SKIP_PULL=0
FORCE=0
GPU_TYPE_OVERRIDE=""
GPU_COUNT_OVERRIDE=""
HEALTH_TIMEOUT_SECONDS=200   # 3.2 min ceiling for model download + load

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
mkdir -p "${LOG_DIR}" 2>/dev/null || LOG_FILE="/tmp/$(basename "${LOG_FILE}")"

log() {
  local level="$1"; shift
  local msg="$*"
  local line
  line="[$(date '+%Y-%m-%d %H:%M:%S')] [${level}] ${msg}"
  echo "${line}" | tee -a "${LOG_FILE}" >&2
}
log_info()  { log "INFO"  "$@"; }
log_warn()  { log "WARN"  "$@"; }
log_error() { log "ERROR" "$@"; }
log_fatal() { log "FATAL" "$@"; exit "${2:-1}"; }

# ---------------------------------------------------------------------------
# CLI parsing
# ---------------------------------------------------------------------------
usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

  --dry-run                 Show what would happen; make no changes.
  --check-only              Run all validation + detection steps and
                             print the resolved TP/DP plan, then exit.
                             Does not pull images or start containers.
  --skip-pull                Skip the docker pull validation step
                             (assumes the image is already present).
  --gpu-type <H100|H200>     Override detected GPU type (testing only).
  --gpu-count <N>             Override detected GPU count (testing only).
  --health-timeout <secs>    Max seconds to wait for /health (default ${HEALTH_TIMEOUT_SECONDS}).
  --force                    Continue even if the VRAM feasibility
                             check warns the model may not fit.
  -h, --help                 Show this help.

Examples:
  $(basename "$0") --check-only
  $(basename "$0") --gpu-type H100 --gpu-count 2 --check-only
  $(basename "$0")
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --check-only) CHECK_ONLY=1; shift ;;
    --skip-pull) SKIP_PULL=1; shift ;;
    --force) FORCE=1; shift ;;
    --gpu-type) GPU_TYPE_OVERRIDE="$2"; shift 2 ;;
    --gpu-count) GPU_COUNT_OVERRIDE="$2"; shift 2 ;;
    --health-timeout) HEALTH_TIMEOUT_SECONDS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

# ---------------------------------------------------------------------------
# Step 1: CUDA version validation (12.8 - 13.3)
# ---------------------------------------------------------------------------
validate_cuda() {
  log_info "Step 1/6: Validating CUDA version (required: ${CUDA_MIN} - ${CUDA_MAX})..."

  if ! command -v nvcc >/dev/null 2>&1; then
    log_fatal "nvcc not found on PATH. Run cuda_setup.sh before deploy_vllm.sh." 1
  fi

  local ver
  ver=$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+' || true)
  if [[ -z "${ver}" ]]; then
    log_fatal "Could not parse CUDA version from nvcc output." 1
  fi

  if awk -v v="${ver}" -v lo="${CUDA_MIN}" -v hi="${CUDA_MAX}" \
      'BEGIN { exit !(v >= lo && v <= hi) }'; then
    log_info "CUDA ${ver} is within supported range."
  else
    log_fatal "CUDA ${ver} is outside supported range (${CUDA_MIN} - ${CUDA_MAX}). Run cuda_setup.sh to remediate." 1
  fi
}

# ---------------------------------------------------------------------------
# Step 2: Phase 1 prerequisite validation
# ---------------------------------------------------------------------------
validate_phase1() {
  log_info "Step 2/6: Validating Phase 1 prerequisites..."

  local failed=0

  for bin in docker curl nvidia-smi; do
    if ! command -v "${bin}" >/dev/null 2>&1; then
      log_error "Missing required binary: ${bin}"
      failed=1
    fi
  done

  if ! docker compose version >/dev/null 2>&1; then
    log_error "Docker Compose (v2 plugin) not available."
    failed=1
  fi

  if ! docker info 2>/dev/null | grep -qi nvidia; then
    log_warn "NVIDIA runtime not visible in 'docker info'; checking real GPU passthrough next."
  fi

  if [[ "${failed}" -eq 1 ]]; then
    log_fatal "Phase 1 prerequisite validation failed. See errors above." 1
  fi

  if [[ "${DRY_RUN}" -eq 1 || "${CHECK_ONLY}" -eq 1 ]]; then
    log_info "[dry-run/check-only] Would run: docker run --rm --gpus all ${GPU_TEST_IMAGE} nvidia-smi"
  elif docker run --rm --gpus all "${GPU_TEST_IMAGE}" nvidia-smi >/dev/null 2>&1; then
    log_info "Docker GPU passthrough verified."
  else
    log_fatal "Docker cannot expose NVIDIA GPUs to containers. vLLM would fail with missing libcuda.so.1. Run ./phase_1_prereqs.sh and re-run this script." 1
  fi

  log_info "Phase 1 prerequisites satisfied."
}

# ---------------------------------------------------------------------------
# Step 3: HF_TOKEN validation
# ---------------------------------------------------------------------------
validate_hf_token() {
  log_info "Step 3/6: Validating HF_TOKEN..."

  if [[ -z "${HF_TOKEN:-}" ]]; then
    log_fatal "HF_TOKEN is not set in the environment. Export it before running this script." 1
  fi

  if command -v curl >/dev/null 2>&1; then
    if curl -fsS -o /dev/null -H "Authorization: Bearer ${HF_TOKEN}" \
        "https://huggingface.co/api/whoami-v2"; then
      log_info "HF_TOKEN authenticated successfully against the HuggingFace API."
    else
      log_warn "HF_TOKEN is set but could not be verified against the HuggingFace API (network or token issue). Continuing — model download will be the real test."
    fi
  fi
}

# ---------------------------------------------------------------------------
# Step 4: Docker image pull validation
# ---------------------------------------------------------------------------
validate_image_pull() {
  if [[ "${SKIP_PULL}" -eq 1 ]]; then
    log_warn "Step 4/6: Skipping image pull validation (--skip-pull)."
    return
  fi

  log_info "Step 4/6: Validating Docker can pull ${IMAGE}..."

  if [[ "${DRY_RUN}" -eq 1 || "${CHECK_ONLY}" -eq 1 ]]; then
    log_info "[dry-run/check-only] Would run: docker pull ${IMAGE}"
    return
  fi

  if docker pull "${IMAGE}"; then
    log_info "Successfully pulled ${IMAGE}."
  else
    log_fatal "Failed to pull ${IMAGE}. Check registry access and disk space." 1
  fi
}

# ---------------------------------------------------------------------------
# Step 5: GPU detection
# ---------------------------------------------------------------------------
GPU_TYPE=""
GPU_COUNT=""

detect_gpus() {
  log_info "Step 5/6: Detecting GPU type and count..."

  if [[ -n "${GPU_TYPE_OVERRIDE}" && -n "${GPU_COUNT_OVERRIDE}" ]]; then
    GPU_TYPE="${GPU_TYPE_OVERRIDE}"
    GPU_COUNT="${GPU_COUNT_OVERRIDE}"
    log_warn "Using GPU override: type=${GPU_TYPE} count=${GPU_COUNT} (testing mode, not detected from hardware)."
    return
  fi

  if ! command -v nvidia-smi >/dev/null 2>&1; then
    log_fatal "nvidia-smi not available; cannot detect GPUs." 6
  fi

  local names
  names=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)
  if [[ -z "${names}" ]]; then
    log_fatal "nvidia-smi returned no GPUs." 6
  fi

  GPU_COUNT=$(echo "${names}" | wc -l | tr -d ' ')
  local raw_first
  raw_first=$(echo "${names}" | head -n1)
  GPU_TYPE=$(normalize_gpu_type "${raw_first}")

  local distinct
  distinct=$(echo "${names}" | sort -u | wc -l | tr -d ' ')
  if [[ "${distinct}" -ne 1 ]]; then
    log_warn "Mixed GPU models detected on this node. Using first reported model (${GPU_TYPE}) for profile resolution."
  fi

  if [[ "${GPU_TYPE}" == "UNKNOWN" ]]; then
    log_fatal "Detected GPU model is not H100 or H200 (raw: '${raw_first}'). Unsupported for this automation." 6
  fi

  log_info "Detected ${GPU_COUNT}x ${GPU_TYPE}."
}

# ---------------------------------------------------------------------------
# Step 6: TP/DP profile resolution + feasibility check
# ---------------------------------------------------------------------------
TP_SIZE=""
DP_SIZE=""

resolve_profile() {
  log_info "Step 6/6: Resolving TP/DP profile for ${GPU_COUNT}x ${GPU_TYPE}..."

  read -r TP_SIZE DP_SIZE <<< "$(resolve_tp_dp "${GPU_TYPE}" "${GPU_COUNT}")"

  if is_curated_profile "${GPU_TYPE}" "${GPU_COUNT}"; then
    log_info "Applied standard profile: TP=${TP_SIZE} DP=${DP_SIZE} (${GPU_COUNT}x ${GPU_TYPE})."
  else
    log_info "No curated profile for ${GPU_COUNT}x ${GPU_TYPE} — applied default: TP=${TP_SIZE} DP=${DP_SIZE} (full tensor parallelism, no DP replication)."
  fi

  configure_runtime_profile "${GPU_TYPE}" "${GPU_COUNT}" "${TP_SIZE}" "${DP_SIZE}"

  # Rough VRAM feasibility heuristic for one model replica (TP GPUs).
  local per_gpu_vram=0
  case "${GPU_TYPE}" in
    H100) per_gpu_vram="${H100_VRAM_GB}" ;;
    H200) per_gpu_vram="${H200_VRAM_GB}" ;;
  esac
  local replica_vram=$(( TP_SIZE * per_gpu_vram ))

  if [[ "${replica_vram}" -lt "${MIN_VRAM_GB_FOR_MODEL}" ]]; then
    log_warn "Per-replica VRAM (~${replica_vram}GB across TP=${TP_SIZE} ${GPU_TYPE}) is below the rough ${MIN_VRAM_GB_FOR_MODEL}GB needed for Llama-3.3-70B-Instruct in bf16 plus KV cache/a
ctivations. This config will likely hit a CUDA OOM during model load."
    if [[ "${FORCE}" -ne 1 ]]; then
      log_fatal "Refusing to launch an undersized config without --force. Re-run with --force to attempt anyway (e.g. for quantized/smaller models on the same pipeline)." 6
    else
      log_warn "--force set: continuing despite feasibility warning."
    fi
  fi
}

# ---------------------------------------------------------------------------
# Step 7: Generate runtime env file
# ---------------------------------------------------------------------------
generate_env_file() {
  log_info "Generating runtime config -> ${ENV_FILE_OUT}"

  local visible_devices
  visible_devices=$(seq -s, 0 $((GPU_COUNT - 1)))

  local tmp_env
  tmp_env="$(mktemp)"
  {
    echo "# Auto-generated by deploy_vllm.sh on $(date -u +%FT%TZ). Do not hand-edit; re-run the script instead."
    echo "VLLM_VISIBLE_DEVICES=${visible_devices}"
    echo "VLLM_TP_SIZE=${TP_SIZE}"
    echo "VLLM_DP_SIZE=${DP_SIZE}"
    echo "VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION}"
    echo "VLLM_MAX_NUM_BATCHED_TOKENS=${VLLM_MAX_NUM_BATCHED_TOKENS}"
    echo "VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS}"
    echo "VLLM_KV_CACHE_DTYPE=${VLLM_KV_CACHE_DTYPE}"
    echo "HF_TOKEN=${HF_TOKEN}"
    echo "MODEL_CACHE=${MODEL_CACHE:-./data}"
  } > "${tmp_env}"

  if [[ "${DRY_RUN}" -eq 1 || "${CHECK_ONLY}" -eq 1 ]]; then
    log_info "[dry-run/check-only] Would write env file:"
    grep -v '^HF_TOKEN=' "${tmp_env}" | sed 's/^/    /' | tee -a "${LOG_FILE}" >&2
    echo "    HF_TOKEN=<redacted>" | tee -a "${LOG_FILE}" >&2
    rm -f "${tmp_env}"
    return
  fi

  mv "${tmp_env}" "${ENV_FILE_OUT}"
  chmod 600 "${ENV_FILE_OUT}"
  log_info "Runtime config written. (HF_TOKEN redacted from logs.)"
  log_info "Runtime defaults: gpu_mem=${VLLM_GPU_MEMORY_UTILIZATION} max_batch_tokens=${VLLM_MAX_NUM_BATCHED_TOKENS} max_seqs=${VLLM_MAX_NUM_SEQS} kv_cache_dtype=${VLLM_KV_CACHE_DTYPE}"
}

# ---------------------------------------------------------------------------
# Step 8: Launch
# ---------------------------------------------------------------------------
launch_vllm() {
  log_info "Launching vLLM via docker compose..."

  if [[ ! -f "${COMPOSE_FILE}" ]]; then
    log_error "Compose file not found: ${COMPOSE_FILE}"
    return 5
  fi

  if [[ "${DRY_RUN}" -eq 1 || "${CHECK_ONLY}" -eq 1 ]]; then
    log_info "[dry-run/check-only] Would run: docker compose --env-file ${ENV_FILE_OUT} -f ${COMPOSE_FILE} up -d"
    return 0
  fi

  docker compose --env-file "${ENV_FILE_OUT}" -f "${COMPOSE_FILE}" down --remove-orphans >/dev/null 2>&1 || true
  if ! docker compose --env-file "${ENV_FILE_OUT}" -f "${COMPOSE_FILE}" up -d --remove-orphans; then
    log_error "docker compose up failed to start the container."
    return 5
  fi
  log_info "Container start requested."
  return 0
}

# ---------------------------------------------------------------------------
# Step 9-10: Health wait + fail-safe detection
# ---------------------------------------------------------------------------
container_logs() {
  docker compose --env-file "${ENV_FILE_OUT}" -f "${COMPOSE_FILE}" logs --no-color "${SERVICE_NAME}" 2>/dev/null || true
}

classify_failure() {
  local logs
  logs="$(container_logs || true)"

  if echo "${logs}" | grep -qiE "CUDA out of memory|torch\.OutOfMemoryError|out of memory|cudaMalloc|cudaErrorMemoryAllocation"; then
    printf 'CUDA Out Of Memory\n'
  elif echo "${logs}" | grep -qiE "NCCL error|NCCL WARN.*fatal|ncclSystemError|ncclUnhandledCudaError"; then
    printf 'NCCL failure\n'
  elif echo "${logs}" | grep -qiE "failed to download|HTTPError.*huggingface|RepositoryNotFoundError|Model download failed"; then
    printf 'Model download failed\n'
  elif echo "${logs}" | grep -qiE "libcuda\\.so\\.1|Failed to infer device type|0 active driver"; then
    printf 'GPU runtime / driver visibility failure\n'
  elif echo "${logs}" | grep -qiE "health|timed out|curl"; then
    printf 'Health check failure\n'
  else
    printf 'vLLM startup failed\n'
  fi
}

fail_with_log_dump() {
  local exit_code="$1"; shift
  local reason="$*"
  log_error "${reason}"
  log_error "---- last 100 lines of container logs ----"
  container_logs | tail -n 100 | tee -a "${LOG_FILE}" >&2
  log_error "---- bringing the stack down ----"
  docker compose --env-file "${ENV_FILE_OUT}" -f "${COMPOSE_FILE}" down >/dev/null 2>&1 || true
  return "${exit_code}"
}

wait_for_health() {
  log_info "Waiting for ${HEALTH_URL} (timeout: ${HEALTH_TIMEOUT_SECONDS}s)..."

  if [[ "${DRY_RUN}" -eq 1 || "${CHECK_ONLY}" -eq 1 ]]; then
    log_info "[dry-run/check-only] Skipping health wait."
    return 0
  fi

  local elapsed=0
  local interval=10
  local state=""

  while [[ "${elapsed}" -lt "${HEALTH_TIMEOUT_SECONDS}" ]]; do
    state=$(docker compose --env-file "${ENV_FILE_OUT}" -f "${COMPOSE_FILE}" ps --format json "${SERVICE_NAME}" 2>/dev/null | grep -o '"State":"[a-z]*"' | head -n1 || true)
    if [[ "${state}" == '"State":"exited"' ]]; then
      fail_with_log_dump 5 "Container exited unexpectedly during bring-up." || return 5
    fi

    if container_logs | grep -qiE "no space left on device|disk quota exceeded"; then
      fail_with_log_dump 2 "Model download failed: disk exhaustion detected in container logs." || return 2
    fi
    if container_logs | grep -qiE "failed to download|HTTPError.*huggingface|RepositoryNotFoundError"; then
      fail_with_log_dump 2 "Model download failed (HuggingFace fetch error) — check HF_TOKEN and model access permissions." || return 2
    fi
    if container_logs | grep -qiE "NCCL error|NCCL WARN.*fatal|ncclSystemError|ncclUnhandledCudaError"; then
      fail_with_log_dump 3 "NCCL failure detected during multi-GPU initialization." || return 3
    fi
    if container_logs | grep -qiE "libcuda\\.so\\.1|Failed to infer device type|0 active driver"; then
      fail_with_log_dump 5 "Container cannot see the NVIDIA driver/GPU runtime. Check NVIDIA Container Toolkit and Docker GPU passthrough." || return 5
    fi

    if curl -fsS -o /dev/null "${HEALTH_URL}" 2>/dev/null; then
      log_info "Health endpoint returned 200 after ${elapsed}s. vLLM is up."
      return 0
    fi

    sleep "${interval}"
    elapsed=$((elapsed + interval))
  done

  fail_with_log_dump 4 "Health endpoint never became healthy within ${HEALTH_TIMEOUT_SECONDS}s." || return 4
}

prompt_config_value() {
  local field="$1"
  local current="$2"
  local kind="$3"
  local value=""

  if [[ ! -t 0 ]]; then
    log_warn "No terminal attached; keeping current value for ${field}: ${current}"
    printf '%s\n' "${current}"
    return 0
  fi

  while true; do
    read -rp "    ${field} [${current}]: " value
    value="${value:-${current}}"
    case "${kind}" in
      numeric)
        if awk -v v="${value}" 'BEGIN { exit !(v + 0 > 0) }'; then
          printf '%s\n' "${value}"
          return 0
        fi
        log_warn "Please enter a positive number for ${field}."
        ;;
      float)
        if [[ "${value}" =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v v="${value}" 'BEGIN { exit !(v + 0 > 0 && v + 0 <= 1) }'; then
          printf '%s\n' "${value}"
          return 0
        fi
        log_warn "Please enter a value between 0.00 and 1.00 for ${field}."
        ;;
      integer)
        if [[ "${value}" =~ ^[0-9]+$ ]] && [[ "${value}" -gt 0 ]]; then
          printf '%s\n' "${value}"
          return 0
        fi
        log_warn "Please enter a positive integer for ${field}."
        ;;
      choice)
        case "${value}" in
          fp8|fp16|bf16|auto)
            printf '%s\n' "${value}"
            return 0
            ;;
        esac
        log_warn "Use one of: fp8, fp16, bf16, auto"
        ;;
    esac
  done
}

show_parameter_explanations() {
  cat <<'EOF'

Parameter explanations:

Tensor Parallelism (TP):
  - Splits a single model across multiple GPUs.
  - Higher TP allows larger models but uses more inter-GPU communication.

Data Parallelism (DP):
  - Creates multiple copies of the model.
  - Higher DP increases throughput and concurrent requests.

GPU Memory Utilization:
  - Controls how much GPU memory vLLM is allowed to consume.
  - Default: 0.90
  - Lower values reduce OOM risk.

Max Batched Tokens:
  - Maximum tokens processed together in one batch.
  - Higher values improve throughput but increase memory consumption.

Max Number of Sequences:
  - Maximum concurrent requests handled by vLLM.
  - Higher values improve concurrency but require more GPU memory.

KV Cache Type:
  - FP8: lower memory usage, better throughput.
  - BF16/default: higher precision, larger memory footprint.

Prefix Caching:
  - Reuses repeated prompt prefixes to reduce latency and improve throughput.

Chunked Prefill:
  - Splits long prompts into chunks during processing to improve efficiency.
EOF
}

show_profile_options() {
  local gpu_type="$1"
  local gpu_count="$2"
  local recommended_tp="$3"
  local recommended_dp="$4"

  echo
  echo "=================================================="
  echo "Detected: ${gpu_count}x ${gpu_type}"
  echo
  echo "Available configurations:"

  case "${gpu_type}:${gpu_count}" in
    H100:2|H200:2)
      echo "1. TP=2 DP=1 (Recommended)"
      echo "   - Full model split across both GPUs"
      echo "   - Maximum memory per model shard"
      echo "   - Recommended for large models like Llama-3.3-70B"
      echo "2. TP=1 DP=2"
      echo "   - One complete model replica per GPU"
      echo "   - Better request-level parallelism"
      echo "   - Useful for smaller models or higher concurrency workloads"
      ;;
    H100:8|H200:8)
      echo "1. TP=2 DP=4 (Recommended)"
      echo "   - Recommended Cogniware benchmark configuration"
      echo "   - Four model replicas, each using two GPUs"
      echo "   - Good throughput and parallel benchmarking"
      echo "2. TP=8 DP=1"
      echo "   - Entire model distributed across all eight GPUs"
      echo "   - Maximum context capacity"
      echo "   - Suitable for extremely large models"
      echo "3. TP=4 DP=2"
      echo "   - Two model replicas, each using four GPUs"
      echo "   - Balanced throughput and model size"
      ;;
    *)
      echo "1. TP=${recommended_tp} DP=${recommended_dp} (Recommended)"
      echo "   - Default profile for this hardware"
      echo "2. TP=${gpu_count} DP=1"
      echo "   - Full tensor parallelism across all GPUs"
      echo "3. TP=1 DP=${gpu_count}"
      echo "   - One full model replica per GPU"
      ;;
  esac

  echo "4. Custom configuration"
  echo "5. Show parameter explanations"
  echo "6. Accept recommended settings"
  echo "=================================================="
}

validate_runtime_config() {
  local tp_size="$1"
  local dp_size="$2"
  local gpu_mem_util="$3"
  local max_batched_tokens="$4"
  local max_num_seqs="$5"
  local kv_cache_dtype="$6"

  if [[ ! "${tp_size}" =~ ^[0-9]+$ ]] || [[ ! "${dp_size}" =~ ^[0-9]+$ ]] || [[ "${tp_size}" -le 0 ]] || [[ "${dp_size}" -le 0 ]]; then
    log_error "TP/DP values must be positive integers."
    return 1
  fi

  if (( tp_size * dp_size != GPU_COUNT )); then
    log_error "TP*DP must equal the detected GPU count (${GPU_COUNT}) for this launch configuration."
    return 1
  fi

  if ! awk -v v="${gpu_mem_util}" 'BEGIN { exit !(v + 0 > 0 && v + 0 <= 1) }'; then
    log_error "GPU memory utilization must be between 0.00 and 1.00."
    return 1
  fi

  if [[ ! "${max_batched_tokens}" =~ ^[0-9]+$ ]] || [[ "${max_batched_tokens}" -le 0 ]]; then
    log_error "Max batched tokens must be a positive integer."
    return 1
  fi

  if [[ ! "${max_num_seqs}" =~ ^[0-9]+$ ]] || [[ "${max_num_seqs}" -le 0 ]]; then
    log_error "Max sequences must be a positive integer."
    return 1
  fi

  case "${kv_cache_dtype}" in
    fp8|fp16|bf16|auto) ;;
    *)
      log_error "KV cache type must be one of: fp8, fp16, bf16, auto"
      return 1
      ;;
  esac

  return 0
}

configure_runtime_profile() {
  local gpu_type="$1"
  local gpu_count="$2"
  local recommended_tp="$3"
  local recommended_dp="$4"
  local choice=""
  local selected_tp="${recommended_tp}"
  local selected_dp="${recommended_dp}"

  if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    log_info "Check-only mode: using recommended configuration TP=${selected_tp} DP=${selected_dp}."
    TP_SIZE="${selected_tp}"
    DP_SIZE="${selected_dp}"
    return 0
  fi

  if [[ ! -t 0 ]]; then
    log_info "No interactive terminal detected; using recommended configuration TP=${selected_tp} DP=${selected_dp}."
    TP_SIZE="${selected_tp}"
    DP_SIZE="${selected_dp}"
    return 0
  fi

  log_info "Launching interactive vLLM configuration wizard for ${gpu_count}x ${gpu_type}."
  while true; do
    show_profile_options "${gpu_type}" "${gpu_count}" "${recommended_tp}" "${recommended_dp}"
    read -rp "Select an option [1-6]: " choice

    case "${choice}" in
      1)
        if [[ "${gpu_type}:${gpu_count}" == "H100:2" ]] || [[ "${gpu_type}:${gpu_count}" == "H200:2" ]]; then
          selected_tp="2"
          selected_dp="1"
        elif [[ "${gpu_type}:${gpu_count}" == "H100:8" ]] || [[ "${gpu_type}:${gpu_count}" == "H200:8" ]]; then
          selected_tp="2"
          selected_dp="4"
        else
          selected_tp="${recommended_tp}"
          selected_dp="${recommended_dp}"
        fi
        ;;
      2)
        if [[ "${gpu_type}:${gpu_count}" == "H100:2" ]] || [[ "${gpu_type}:${gpu_count}" == "H200:2" ]]; then
          selected_tp="1"
          selected_dp="2"
        elif [[ "${gpu_type}:${gpu_count}" == "H100:8" ]] || [[ "${gpu_type}:${gpu_count}" == "H200:8" ]]; then
          selected_tp="8"
          selected_dp="1"
        else
          selected_tp="${gpu_count}"
          selected_dp="1"
        fi
        ;;
      3)
        if [[ "${gpu_type}:${gpu_count}" == "H100:8" ]] || [[ "${gpu_type}:${gpu_count}" == "H200:8" ]]; then
          selected_tp="4"
          selected_dp="2"
        else
          selected_tp="${gpu_count}"
          selected_dp="1"
        fi
        ;;
      4)
        local value=""
        value="$(prompt_config_value "tensor-parallelism" "${selected_tp}" integer)"
        selected_tp="${value}"
        value="$(prompt_config_value "data-parallelism" "${selected_dp}" integer)"
        selected_dp="${value}"
        value="$(prompt_config_value "gpu-memory-utilization" "${VLLM_GPU_MEMORY_UTILIZATION}" float)"
        VLLM_GPU_MEMORY_UTILIZATION="${value}"
        value="$(prompt_config_value "max-num-batched-tokens" "${VLLM_MAX_NUM_BATCHED_TOKENS}" integer)"
        VLLM_MAX_NUM_BATCHED_TOKENS="${value}"
        value="$(prompt_config_value "max-num-seqs" "${VLLM_MAX_NUM_SEQS}" integer)"
        VLLM_MAX_NUM_SEQS="${value}"
        value="$(prompt_config_value "kv-cache-dtype" "${VLLM_KV_CACHE_DTYPE}" choice)"
        VLLM_KV_CACHE_DTYPE="${value}"

        if ! validate_runtime_config "${selected_tp}" "${selected_dp}" "${VLLM_GPU_MEMORY_UTILIZATION}" "${VLLM_MAX_NUM_BATCHED_TOKENS}" "${VLLM_MAX_NUM_SEQS}" "${VLLM_KV_CACHE_DTYPE}"; then
          log_warn "Custom configuration rejected; please try again."
          continue
        fi
        log_info "Custom vLLM configuration validated: TP=${selected_tp} DP=${selected_dp} gpu_mem=${VLLM_GPU_MEMORY_UTILIZATION} max_batch_tokens=${VLLM_MAX_NUM_BATCHED_TOKENS} max_seqs=${VLLM_MAX_NUM_SEQS} kv_cache_dtype=${VLLM_KV_CACHE_DTYPE}."
        TP_SIZE="${selected_tp}"
        DP_SIZE="${selected_dp}"
        return 0
        ;;
      5)
        show_parameter_explanations
        continue
        ;;
      6)
        selected_tp="${recommended_tp}"
        selected_dp="${recommended_dp}"
        ;;
      *)
        log_warn "Please choose a number from 1-6."
        continue
        ;;
    esac

    if ! validate_runtime_config "${selected_tp}" "${selected_dp}" "${VLLM_GPU_MEMORY_UTILIZATION}" "${VLLM_MAX_NUM_BATCHED_TOKENS}" "${VLLM_MAX_NUM_SEQS}" "${VLLM_KV_CACHE_DTYPE}"; then
      log_warn "Selected profile is invalid for the detected GPU count; choose again."
      continue
    fi

    log_info "Selected vLLM configuration: TP=${selected_tp} DP=${selected_dp} gpu_mem=${VLLM_GPU_MEMORY_UTILIZATION} max_batch_tokens=${VLLM_MAX_NUM_BATCHED_TOKENS} max_seqs=${VLLM_MAX_NUM_SEQS} kv_cache_dtype=${VLLM_KV_CACHE_DTYPE}."
    TP_SIZE="${selected_tp}"
    DP_SIZE="${selected_dp}"
    return 0
  done
}

show_recovery_menu() {
  local detected_error="$1"
  local next_gpu_mem
  local next_batched_tokens
  local next_max_seqs

  next_gpu_mem=$(awk -v v="${VLLM_GPU_MEMORY_UTILIZATION}" 'BEGIN { new = v - 0.05; if (new < 0.50) new = 0.50; printf "%.2f", new }')
  next_batched_tokens=$(( VLLM_MAX_NUM_BATCHED_TOKENS / 2 ))
  next_max_seqs=$(( VLLM_MAX_NUM_SEQS / 2 ))

  echo
  echo "=================================================="
  echo "vLLM startup failed."
  echo
  echo "Detected error:"
  echo "${detected_error}"
  echo
  echo "Choose an action:"
  echo "1. Reduce GPU memory utilization"
  echo "   ${VLLM_GPU_MEMORY_UTILIZATION} -> ${next_gpu_mem}"
  echo "2. Disable FP8 KV cache"
  echo "3. Reduce max batched tokens"
  echo "   ${VLLM_MAX_NUM_BATCHED_TOKENS} -> ${next_batched_tokens}"
  echo "4. Reduce max sequences"
  echo "   ${VLLM_MAX_NUM_SEQS} -> ${next_max_seqs}"
  echo "5. Edit configuration manually"
  echo "6. Retry launch"
  echo "7. Abort"
  echo "=================================================="
}

handle_recovery_menu() {
  local failure_code="$1"
  local detected_error="$2"

  if [[ "${DRY_RUN}" -eq 1 || "${CHECK_ONLY}" -eq 1 ]]; then
    log_warn "Recovery menu skipped in dry-run/check-only mode."
    return 1
  fi

  if [[ ! -t 0 ]]; then
    log_warn "No interactive terminal detected; aborting after startup failure."
    return 1
  fi

  while true; do
    show_recovery_menu "${detected_error}"
    read -rp "Select an option [1-7]: " choice

    case "${choice}" in
      1)
        VLLM_GPU_MEMORY_UTILIZATION="$(awk -v v="${VLLM_GPU_MEMORY_UTILIZATION}" 'BEGIN { new = v - 0.05; if (new < 0.50) new = 0.50; printf "%.2f", new }')"
        log_warn "Reduced GPU memory utilization to ${VLLM_GPU_MEMORY_UTILIZATION}."
        return 0
        ;;
      2)
        VLLM_KV_CACHE_DTYPE="fp16"
        log_warn "Disabled FP8 KV cache by setting kv-cache-dtype=${VLLM_KV_CACHE_DTYPE}."
        return 0
        ;;
      3)
        VLLM_MAX_NUM_BATCHED_TOKENS=$(( VLLM_MAX_NUM_BATCHED_TOKENS / 2 ))
        log_warn "Reduced max batched tokens to ${VLLM_MAX_NUM_BATCHED_TOKENS}."
        return 0
        ;;
      4)
        VLLM_MAX_NUM_SEQS=$(( VLLM_MAX_NUM_SEQS / 2 ))
        log_warn "Reduced max sequences to ${VLLM_MAX_NUM_SEQS}."
        return 0
        ;;
      5)
        local value=""
        value="$(prompt_config_value "gpu-memory-utilization" "${VLLM_GPU_MEMORY_UTILIZATION}" float)"
        VLLM_GPU_MEMORY_UTILIZATION="${value}"
        value="$(prompt_config_value "max-num-batched-tokens" "${VLLM_MAX_NUM_BATCHED_TOKENS}" integer)"
        VLLM_MAX_NUM_BATCHED_TOKENS="${value}"
        value="$(prompt_config_value "max-num-seqs" "${VLLM_MAX_NUM_SEQS}" integer)"
        VLLM_MAX_NUM_SEQS="${value}"
        value="$(prompt_config_value "kv-cache-dtype" "${VLLM_KV_CACHE_DTYPE}" choice)"
        VLLM_KV_CACHE_DTYPE="${value}"
        value="$(prompt_config_value "tensor-parallel-size" "${TP_SIZE}" integer)"
        TP_SIZE="${value}"
        value="$(prompt_config_value "data-parallel-size" "${DP_SIZE}" integer)"
        DP_SIZE="${value}"
        log_warn "Manual configuration updated. The next launch will regenerate the runtime env file."
        return 0
        ;;
      6)
        log_info "Retrying launch with the current configuration."
        return 0
        ;;
      7)
        log_warn "Aborting after startup failure."
        return 1
        ;;
      *)
        log_warn "Please choose a number from 1-7."
        ;;
    esac
  done
}

run_launch_with_recovery() {
  local attempt=0
  local launch_rc=0
  local health_rc=0
  local detected_error=""

  while true; do
    attempt=$((attempt + 1))
    log_info "Launch attempt ${attempt}"
    generate_env_file

    launch_vllm || launch_rc=$?
    if [[ "${launch_rc}" -ne 0 ]]; then
      detected_error="docker compose failed to start the container"
      if handle_recovery_menu "${launch_rc}" "${detected_error}"; then
        launch_rc=0
        continue
      fi
      return "${launch_rc}"
    fi

    wait_for_health || health_rc=$?
    if [[ "${health_rc}" -eq 0 ]]; then
      return 0
    fi

    detected_error="$(classify_failure)"
    if handle_recovery_menu "${health_rc}" "${detected_error}"; then
      health_rc=0
      continue
    fi
    return "${health_rc}"
  done
}

# ---------------------------------------------------------------------------
# EXTENSION POINT: Performance Harness (Shockwave / AIPerf)
# Not implemented yet. Once vLLM bring-up is proven stable, a function
# like `run_performance_harness()` plugs in here, invoked only after
# wait_for_health() returns success.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# EXTENSION POINT: Quality Harness (GenAI EvalQ Platform)
# Not implemented yet. A function like `run_quality_harness()` plugs in
# here under the same precondition: only after a verified-healthy vLLM.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
  log_info "=== Cogniware vLLM bring-up starting (log: ${LOG_FILE}) ==="

  validate_cuda
  validate_phase1
  validate_hf_token
  validate_image_pull
  detect_gpus
  resolve_profile

  if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    log_info "--check-only: validation + profile resolution complete. Plan: ${GPU_COUNT}x ${GPU_TYPE} -> TP=${TP_SIZE} DP=${DP_SIZE}. No changes made."
    generate_env_file
    exit 0
  fi

  run_launch_with_recovery
  local rc=$?
  if [[ "${rc}" -eq 0 ]]; then
    log_info "=== vLLM bring-up complete and healthy ==="
    return 0
  fi

  log_error "vLLM bring-up did not become healthy after the recovery flow."
  exit "${rc}"
}

main "$@"

