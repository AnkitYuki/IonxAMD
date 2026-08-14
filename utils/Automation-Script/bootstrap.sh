#!/usr/bin/env bash
# bootstrap.sh — one-shot GPU host prep + vLLM bring-up
#
# Usage:
#   HF_TOKEN=hf_xxx ./bootstrap.sh        prep host, then bring up vLLM
#   HF_TOKEN=hf_xxx ./bootstrap.sh --yes  same, no prompts
#   ./bootstrap.sh --dry-run              show prep + vLLM plan, changing nothing
#   ./bootstrap.sh --help

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$SCRIPT_DIR/common.sh"
source "$SCRIPT_DIR/phase_1_prereqs.sh"

# Teammate's CUDA setup tool, run as a subprocess in Phase 0 (see phase_0_cuda).
CUDA_SETUP_SCRIPT="${CUDA_SETUP_SCRIPT:-$SCRIPT_DIR/cuda_setup_v2.sh}"
GPU_DETECTOR="${GPU_DETECTOR:-$SCRIPT_DIR/gpu_detector.sh}"
PROFILE_LOADER="${PROFILE_LOADER:-$SCRIPT_DIR/profile_loader.sh}"
CONFIGS_DIR="${CONFIGS_DIR:-$SCRIPT_DIR/configs}"
MODEL_TEMPLATES_DIR="${MODEL_TEMPLATES_DIR:-$CONFIGS_DIR/models}"
AWS_SETUP_SCRIPT="${AWS_SETUP_SCRIPT:-$SCRIPT_DIR/aws_setup.sh}"
QUALITY_BOOTSTRAP="${QUALITY_BOOTSTRAP:-$SCRIPT_DIR/quality-harness/quality_bootstrap.sh}"
PERF_BOOTSTRAP="${PERF_BOOTSTRAP:-$SCRIPT_DIR/performance-harness/perf_bootstrap.sh}"
VENV_DIR="${COGNIWARE_VENV_DIR:-$SCRIPT_DIR/venv}"

# CUDA version to request when no CUDA is already active on the box (first
# run on a freshly-rented GPU host) and this run has no tty to prompt with
# (the default for phase_0_cuda — see STAGE 1 below). cuda_setup_v2.sh's own
# core rule is that it NEVER silently defaults a version; that rule is about
# a human running it directly. Here bootstrap.sh is the one deciding, and it
# needs some explicit answer to hand it, or Phase 0 dies on every fresh box
# with "no terminal available for the interactive menu". Override with
# CUDA_VERSION=13.1 ./bootstrap.sh, or pass --cuda-version 13.1 on the CLI,
# if you want a newer default.
CUDA_VERSION="${CUDA_VERSION:-12.8}"
# Set to 1 only when --cuda-version was passed explicitly on the CLI (not
# just via the env-var default above). Distinguishes "the user asked for
# this specific version, even if a different one is already active" from
# "this is just the fallback for a fresh box" — see resolve_target_cuda_version.
CUDA_VERSION_EXPLICIT=0
CUDA_SUPPORTED_VERSIONS=(12.8 12.9 13.0 13.1 13.2 13.3)
TARGET_CUDA_VERSION=""
# Set via --align-driver or the interactive CUDA menu: also upgrade the
# NVIDIA driver to the branch aligned with the chosen CUDA version
# (cuda_setup_v2.sh owns the actual table: 12.8->570, 12.9->575, 13.x->580).
# NOTE: a driver change requires a reboot, and bootstrap NEVER reboots
# mid-deploy — if the driver is upgraded in Phase 0, bootstrap stops with
# clear "reboot, then re-run" instructions instead of continuing.
ALIGN_DRIVER=0

# Rough per-GPU VRAM (GB) and per-model minimum VRAM-per-replica (GB) —
# ported from deploy_vllm.sh's feasibility heuristic. Used only as a
# pre-flight sanity check (see check_vram_feasibility) so an undersized TP
# pick fails fast with a clear message instead of a CUDA OOM ten minutes
# into model loading. Not an exact bound — weights only, with headroom for
# KV cache/activations baked into the minimums, not computed precisely.
declare -A GPU_VRAM_GB=(
  [H100]=80
  [H200]=141
)
declare -A MODEL_MIN_VRAM_GB=(
  [llama-3.1-8b-instruct]=20
  [llama-3.3-70b-instruct]=150
)

YES=0
CONFIGURE_AWS=0
FORCE=0
# Post-platform opt-in steps — set by --aws/--quality/--perf or the
# interactive menu shown after platform prep (see post_platform_menu).
RUN_AWS=0
RUN_QUALITY=0
RUN_PERF=0

# Phase 0 — CUDA environment setup, delegated to the standalone cuda_setup_v2.sh.
#
# Run as a SUBPROCESS (not sourced): that script has its own main, its own
# set -Eeuo pipefail, its own arg parsing, and can exit/reboot. Isolating it in
# a child process keeps all of that from disturbing this orchestrator.
#
# NO MID-DEPLOY REBOOT: we run it with stdin disconnected (</dev/null) and
# never pass --allow-driver-upgrade. The script's ONLY interactive prompt is the
# cross-family driver-upgrade confirmation; with no tty and no flag it refuses
# that path and exits instead of rebooting. If an active supported CUDA toolkit
# is already present, bootstrap passes that version explicitly so the helper can
# validate it without invoking its interactive menu.
#
# HARD GATE: we require a working CUDA toolkit (nvcc) afterward, or we stop.
# But we gate on nvcc specifically — NOT on the CUDA script's overall exit code —
# because that script also runs a Docker GPU-passthrough test, and Docker + the
# NVIDIA Container Toolkit are only set up later in Phase 1. A not-ready-yet
# Docker test must not block the run; a genuinely missing toolkit must.
active_cuda_version() {
  local active=""
  if [[ -L /usr/local/cuda ]]; then
    active="$(readlink -f /usr/local/cuda 2>/dev/null | grep -oE '[0-9]+\.[0-9]+$' || true)"
  fi
  if [[ -z "$active" ]] && have nvcc; then
    active="$(nvcc --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' || true)"
  fi
  case "$active" in
    12.8|12.9|13.0|13.1|13.2|13.3) printf '%s\n' "$active" ;;
  esac
}

is_supported_cuda_version() {
  local v="$1" candidate
  for candidate in "${CUDA_SUPPORTED_VERSIONS[@]}"; do
    [[ "$v" == "$candidate" ]] && return 0
  done
  return 1
}

# Interactive "which CUDA version?" menu (12.8-13.3), shown only on an
# attended run (has a tty, not --yes/--dry-run) that didn't already pin a
# version via --cuda-version. Matches the style of choose_model/choose_profile
# below. Setting CUDA_VERSION_EXPLICIT=1 here makes resolve_target_cuda_version
# treat the selection the same as an explicit --cuda-version flag — including
# requesting an upgrade if it differs from whatever's currently active.
choose_cuda_version_interactive() {
  local active_cuda="" preselect="" choice
  active_cuda="$(active_cuda_version)"
  preselect="${active_cuda:-$CUDA_VERSION}"

  echo
  log "Select the CUDA version for this box (supported range: 12.8-13.3)."
  local i=1
  for v in "${CUDA_SUPPORTED_VERSIONS[@]}"; do
    local tag=""
    [[ "$v" == "$active_cuda" ]] && tag="  (currently active)"
    echo "      $i) CUDA $v$tag"
    i=$((i+1))
  done
  echo

  read -rp "    Select CUDA version [1-${#CUDA_SUPPORTED_VERSIONS[@]}] (Enter = ${preselect}): " choice
  if [[ -z "$choice" ]]; then
    CUDA_VERSION="$preselect"
  elif [[ "$choice" =~ ^[0-9]+$ ]] && (( choice >= 1 && choice <= ${#CUDA_SUPPORTED_VERSIONS[@]} )); then
    CUDA_VERSION="${CUDA_SUPPORTED_VERSIONS[$((choice-1))]}"
  else
    warn "Invalid choice — keeping ${preselect}."
    CUDA_VERSION="$preselect"
  fi
  CUDA_VERSION_EXPLICIT=1
  ok "CUDA version selected: $CUDA_VERSION"

  # Optional driver alignment: upgrade the NVIDIA driver to the branch paired
  # with the selected CUDA version, not just keep whatever meets the minimum.
  # Default is No (previous behavior: driver untouched when it meets the
  # floor). Saying "y" is the explicit driver-change authorization that
  # cuda_setup_v2.sh requires — and means Phase 0 will STOP for a reboot.
  if [[ "$ALIGN_DRIVER" != "1" ]]; then
    local align_reply=""
    echo
    echo "    Optionally, the NVIDIA driver can also be upgraded to the branch"
    echo "    aligned with CUDA $CUDA_VERSION (driver + CUDA matched together)."
    echo "    This requires a REBOOT: bootstrap will stop after the driver"
    echo "    install and you re-run it after rebooting."
    echo "    If you decline:"
    echo "      - driver already meets CUDA $CUDA_VERSION's minimum -> only the"
    echo "        CUDA toolkit is upgraded, driver untouched (no reboot)"
    echo "      - driver BELOW the minimum -> the CUDA upgrade is skipped and"
    echo "        this run continues on the currently active CUDA version"
    read -rp "    Also upgrade the NVIDIA driver for CUDA $CUDA_VERSION? [y/N]: " align_reply
    if [[ "$align_reply" =~ ^[Yy]([Ee][Ss])?$ ]]; then
      ALIGN_DRIVER=1
      ok "Driver upgrade authorized (Phase 0 will stop for a reboot if the driver changes)."
    fi
  fi
}

# Decides which CUDA version to hand to cuda_setup_v2.sh, and sets the
# result in TARGET_CUDA_VERSION (a plain variable, not stdout, since log()
# below writes to stdout and would otherwise get captured by `$(...)`).
#
# Default (no --cuda-version given): validate whatever is already active, or
# fall back to CUDA_VERSION on a fresh box — unchanged from before this
# option existed. Only when the user explicitly passes --cuda-version for a
# version that differs from the active one do we request an upgrade instead
# of silently re-validating the active version.
resolve_target_cuda_version() {
  local active_cuda=""
  active_cuda="$(active_cuda_version)"

  if [[ "$CUDA_VERSION_EXPLICIT" == "1" && -n "$active_cuda" && "$CUDA_VERSION" != "$active_cuda" ]]; then
    log "CUDA $active_cuda is active, but $CUDA_VERSION was explicitly requested (--cuda-version) — requesting an upgrade instead of validating $active_cuda."
    TARGET_CUDA_VERSION="$CUDA_VERSION"
  elif [[ -n "$active_cuda" ]]; then
    TARGET_CUDA_VERSION="$active_cuda"
  else
    log "No CUDA toolkit detected — requesting CUDA $CUDA_VERSION (override with --cuda-version <ver> or CUDA_VERSION=<ver>)."
    TARGET_CUDA_VERSION="$CUDA_VERSION"
  fi
}

activate_project_venv() {
  if [[ -f "$VENV_DIR/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
    ok "Python virtual environment active: $VIRTUAL_ENV"
  fi
}

detect_gpu_profile() {
  if [[ ! -f "$GPU_DETECTOR" ]]; then
    die "GPU detector not found: $GPU_DETECTOR"
  fi

  local detector_out
  detector_out="$(bash "$GPU_DETECTOR")" || die "GPU detection failed. Ensure nvidia-smi is available."
  read -r GPU_TYPE GPU_COUNT <<< "$detector_out"
  if [[ -z "$GPU_TYPE" || -z "$GPU_COUNT" ]]; then
    die "GPU detector returned invalid output: $detector_out"
  fi

  log "Detected GPU Type : $GPU_TYPE"
  log "Detected GPU Count: $GPU_COUNT"
}

load_profiles() {
  if [[ ! -f "$PROFILE_LOADER" ]]; then
    die "Profile loader not found: $PROFILE_LOADER"
  fi

  profile_lines=()
  while IFS= read -r line; do
    profile_lines+=("$line")
  done < <(bash "$PROFILE_LOADER" "$GPU_TYPE" "$GPU_COUNT")
  if [[ ${#profile_lines[@]} -eq 0 ]]; then
    die "No profiles found for ${GPU_TYPE} ${GPU_COUNT}x"
  fi

  profiles=()
  profile_tps=()
  profile_dps=()
  profile_paths=()
  profile_default_index=1

  for line in "${profile_lines[@]}"; do
    IFS='|' read -r path tp dp is_default <<< "$line"
    profiles+=("$path|$tp|$dp|$is_default")
    profile_paths+=("$path")
    profile_tps+=("$tp")
    profile_dps+=("$dp")
    if [[ "$is_default" == "true" ]]; then
      profile_default_index=${#profile_paths[@]}
    fi
  done
}

choose_model() {
  local selection
  local model_files=()
  local model_names=()
  local model_ids=()

  if [[ ! -d "$MODEL_TEMPLATES_DIR" ]]; then
    die "Model templates directory not found: $MODEL_TEMPLATES_DIR"
  fi

  while IFS= read -r file; do
    model_files+=("$file")
  done < <(find "$MODEL_TEMPLATES_DIR" -maxdepth 1 -type f \( -name '*.yaml' -o -name '*.yml' \) | sort)

  if [[ ${#model_files[@]} -eq 0 ]]; then
    die "No model templates found in $MODEL_TEMPLATES_DIR"
  fi

  for file in "${model_files[@]}"; do
    local base
    base="$(basename "$file")"
    base="${base%.*}"
    model_names+=("$base")
    model_ids+=("$base")
  done

  while true; do
    printf '%s\n' "=================================================="
    printf 'Select model to deploy:\n\n'
    for i in "${!model_names[@]}"; do
      local label
      label="${model_names[$i]}"
      if [[ "$label" == "llama-3.1-8b-instruct" ]]; then
        printf '%s. %s (recommended for functional testing on 1xH100)\n' "$((i+1))" "$label"
      elif [[ "$label" == "llama-3.3-70b-instruct" ]]; then
        printf '%s. %s (production/benchmark model)\n' "$((i+1))" "$label"
      else
        printf '%s. %s\n' "$((i+1))" "$label"
      fi
    done
    printf '%s\n' "=================================================="
    read -rp "Choose model [1-${#model_names[@]}]: " selection

    if [[ "$selection" =~ ^[0-9]+$ ]] && (( selection >= 1 && selection <= ${#model_names[@]} )); then
      selected_model_id="${model_ids[$((selection-1))]}"
      selected_model_template="$MODEL_TEMPLATES_DIR/${selected_model_id}.yaml"
      if [[ ! -f "$selected_model_template" ]]; then
        die "Selected model template not found: $selected_model_template"
      fi
      ok "Selected model: $selected_model_id"
      log "Model template: $selected_model_template"
      break
    fi

    printf '[WARN] Choose a valid model option.\n'
  done
}

show_profile_menu() {
  local default_i default_text
  default_i=$((profile_default_index))
  printf '%s\n' "=================================================="
  printf 'Detected Hardware:\n\n'
  printf 'GPU Type : %s\n' "$GPU_TYPE"
  printf 'GPU Count: %s\n\n' "$GPU_COUNT"
  printf 'Discovered Profiles:\n\n'
  printf '1. %s  TP=%s DP=%s (DEFAULT)\n' "$(basename "${profile_paths[$default_i-1]}")" "${profile_tps[$default_i-1]}" "${profile_dps[$default_i-1]}"
  printf '   Full tensor parallelism across all GPUs\n\n'
  local idx=2
  for i in "${!profile_paths[@]}"; do
    if [[ $((i+1)) -eq default_i ]]; then
      continue
    fi
    printf '%s. %s  TP=%s DP=%s\n' "$idx" "$(basename "${profile_paths[$i]}")" "${profile_tps[$i]}" "${profile_dps[$i]}"
    case "${profile_tps[$i]}" in
      "${GPU_COUNT}")
        printf '   Full tensor parallelism across all GPUs\n'
        ;;
      "$(($GPU_COUNT/2))")
        printf '   Two model replicas, each using %s GPUs\n' "$((GPU_COUNT/2))"
        ;;
      *)
        printf '   Four model replicas, each using %s GPUs\n' "$((GPU_COUNT/4))"
        ;;
    esac
    printf '\n'
    idx=$((idx+1))
  done
  printf '%s. Explain TP and DP\n' "$idx"
  idx=$((idx+1))
  printf '%s. Custom configuration (future)\n' "$idx"
  printf 'Press ENTER to use recommended profile.\n'
  printf '%s\n' "=================================================="
}

explain_tp_dp() {
  cat <<EOF

Tensor Parallelism (TP):
  Splits one model across multiple GPUs.
  Higher TP allows larger models to fit in memory.

Data Parallelism (DP):
  Creates multiple copies of the model.
  Higher DP increases throughput and concurrent requests.

Examples for ${GPU_COUNT} GPUs:

TP=${GPU_COUNT} DP=1:
  One model using all GPUs.

TP=$((GPU_COUNT/2)) DP=2:
  Two model replicas using $((GPU_COUNT/2)) GPUs each.

TP=$((GPU_COUNT/4)) DP=4:
  Four model replicas using $((GPU_COUNT/4)) GPUs each.
EOF
}

choose_profile() {
  local selection
  local default_i=$profile_default_index
  local total_profiles=${#profile_paths[@]}
  local explain_option=$((total_profiles + 1))
  local custom_option=$((total_profiles + 2))

  while true; do
    show_profile_menu
    read -rp "Select profile [ENTER=default]: " selection
    if [[ -z "$selection" ]]; then
      selected_profile="${profile_paths[$default_i-1]}"
      selected_tp="${profile_tps[$default_i-1]}"
      selected_dp="${profile_dps[$default_i-1]}"
      break
    fi
    if [[ "$selection" =~ ^[0-9]+$ ]]; then
      local option_index=$selection
      if (( option_index == 1 )); then
        selected_profile="${profile_paths[$default_i-1]}"
        selected_tp="${profile_tps[$default_i-1]}"
        selected_dp="${profile_dps[$default_i-1]}"
        break
      fi
      if (( option_index >= 2 && option_index <= total_profiles )); then
        local other_index=$((option_index - 2))
        if (( other_index >= default_i-1 )); then
          other_index=$((other_index + 1))
        fi
        selected_profile="${profile_paths[$other_index]}"
        selected_tp="${profile_tps[$other_index]}"
        selected_dp="${profile_dps[$other_index]}"
        break
      fi
      if (( option_index == explain_option )); then
        explain_tp_dp
        continue
      fi
      if (( option_index == custom_option )); then
        printf '[WARN] Custom configuration is not implemented yet.\n'
        continue
      fi
    fi
    printf '[WARN] Choose a valid option.\n'
  done
  ok "Selected profile: $(basename "$selected_profile")"
  log "Compose file: $selected_profile"
}

# The vLLM application stage needs a Hugging Face token to download the
# model (configs/models/*.yaml sets HF_TOKEN=${HF_TOKEN} in the container).
# Scan the environment first; only prompt if it's genuinely unset, and only
# when there's a terminal to prompt on — an unattended run with no token
# still fails loudly instead of launching a container that would
# crash-loop on the gated-model download.
ensure_hf_token() {
  if [[ -n "${HF_TOKEN:-}" ]]; then
    ok "HF_TOKEN found in environment."
    return 0
  fi

  if [[ ! -t 0 ]]; then
    die "HF_TOKEN is not set and no terminal is available to prompt for one.
        Re-run as: HF_TOKEN=hf_xxx ./bootstrap.sh --deploy vllm"
  fi

  warn "HF_TOKEN is not set. The vLLM application stage needs a Hugging Face token to download the model."
  local token
  while true; do
    read -rsp "    Enter your Hugging Face token (hidden, get one at https://huggingface.co/settings/tokens): " token
    echo
    [[ -n "$token" ]] && break
    warn "Token cannot be empty."
  done
  if [[ "$token" != hf_* ]]; then
    warn "That doesn't look like a typical Hugging Face token (usually starts with 'hf_') — continuing anyway."
  fi
  export HF_TOKEN="$token"
  ok "HF_TOKEN set for this run (not persisted anywhere — export it yourself next time to skip this prompt)."
}

# Heuristic pre-flight VRAM check, ported from deploy_vllm.sh (see
# GPU_VRAM_GB / MODEL_MIN_VRAM_GB above). Runs after choose_profile() so
# selected_tp and GPU_TYPE are both known. --force bypasses it for models or
# hardware combinations not covered by these rough tables.
check_vram_feasibility() {
  local per_gpu="${GPU_VRAM_GB[$GPU_TYPE]:-0}"
  local min_needed="${MODEL_MIN_VRAM_GB[$selected_model_id]:-0}"
  if [[ "$per_gpu" -eq 0 || "$min_needed" -eq 0 || -z "${selected_tp:-}" ]]; then
    return 0   # unrecognized GPU type or model — nothing to check against
  fi

  local replica_vram=$(( selected_tp * per_gpu ))
  if (( replica_vram >= min_needed )); then
    ok "VRAM feasibility: TP=${selected_tp} x ${per_gpu}GB (${GPU_TYPE}) = ${replica_vram}GB, >= the ~${min_needed}GB rough minimum for ${selected_model_id}."
    return 0
  fi

  warn "VRAM feasibility: TP=${selected_tp} x ${per_gpu}GB (${GPU_TYPE}) = ${replica_vram}GB, below the rough ${min_needed}GB minimum for ${selected_model_id}."
  warn "This will likely hit a CUDA OOM during model load. Pick a profile with a higher TP, or a smaller model."
  if [[ "$FORCE" == "1" ]]; then
    warn "--force set: continuing despite the feasibility warning."
    return 0
  fi
  if [[ "$DRY_RUN" == "1" || "$CHECK_ONLY" == "1" ]]; then
    warn "Continuing in dry-run/check-only mode so the rest of the plan can still be shown; a real run would stop here without --force."
    return 0
  fi
  die "Refusing to launch an undersized configuration without --force. Re-run with --force to attempt anyway (e.g. for a quantized variant on the same pipeline)."
}

build_runtime_compose() {
  local profile_path="$1"
  local model_template_path="$2"
  local runtime_compose="$3"

  if [[ ! -f "$profile_path" ]]; then
    die "Selected profile not found: $profile_path"
  fi
  if [[ ! -f "$model_template_path" ]]; then
    die "Selected model template not found: $model_template_path"
  fi

  ensure_python_environment

  python_cmd - "$profile_path" "$model_template_path" "$runtime_compose" <<'PY'
import sys, os, yaml, json
profile_path, model_template_path, runtime_compose = sys.argv[1:4]
with open(profile_path, 'r', encoding='utf-8') as fh:
    profile = yaml.safe_load(fh) or {}
with open(model_template_path, 'r', encoding='utf-8') as fh:
    model_template = yaml.safe_load(fh) or {}

# Start from the model template and overlay profile-level service content.
# The profile file is expected to contain the full compose config for the selected TP/DP.
combined = dict(model_template)
if isinstance(profile, dict):
    combined.update(profile)

# Merge services by replacing the model template service with the profile service.
if isinstance(profile.get('services'), dict):
    services = dict(model_template.get('services', {}))
    services.update(profile.get('services', {}))
    combined['services'] = services

# Ensure the selected profile's service is present.
if isinstance(combined.get('services'), dict) and 'cogniware-inference-service' in combined['services']:
    service = combined['services']['cogniware-inference-service']
    if isinstance(service, dict):
        service.setdefault('environment', [])
        if isinstance(service.get('environment'), list):
            env = service['environment']
            if not any(isinstance(item, str) and item.startswith('VLLM_TP_SIZE=') for item in env):
                env.append('VLLM_TP_SIZE=${VLLM_TP_SIZE}')
            if not any(isinstance(item, str) and item.startswith('VLLM_DP_SIZE=') for item in env):
                env.append('VLLM_DP_SIZE=${VLLM_DP_SIZE}')

with open(runtime_compose, 'w', encoding='utf-8') as fh:
    yaml.safe_dump(combined, fh, sort_keys=False)
PY

  if [[ ! -f "$runtime_compose" ]]; then
    die "Failed to create runtime compose file: $runtime_compose"
  fi
}

# Writes the vars configs/models/*.yaml need via bare ${VAR} substitution
# (HF token + vLLM tuning knobs — see common.sh) to a --env-file for `docker
# compose`. Regenerated before every launch/retry so a tuning change (e.g. a
# lower VLLM_GPU_MEMORY_UTILIZATION after an OOM) takes effect on the next
# `up -d`. Not committed (see .gitignore) since it carries HF_TOKEN.
write_runtime_env_file() {
  local env_file="$1"
  {
    echo "# Auto-generated by bootstrap.sh. Do not hand-edit; re-run to regenerate."
    echo "HF_TOKEN=${HF_TOKEN}"
    echo "VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION}"
    echo "VLLM_MAX_NUM_BATCHED_TOKENS=${VLLM_MAX_NUM_BATCHED_TOKENS}"
    echo "VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS}"
    echo "VLLM_KV_CACHE_DTYPE=${VLLM_KV_CACHE_DTYPE}"
  } > "$env_file"
  chmod 600 "$env_file"
}

# Poll vLLM's /health endpoint (see the healthcheck: block in
# configs/models/*.yaml — same URL, same intent) so we only report success
# once the model has actually finished loading, not just once the container
# was created. --health-timeout / HEALTH_TIMEOUT_SECS controls the ceiling;
# the default (2700s) leaves room for a large model download on a cold cache.
# Returns 1 (does not die) on timeout/exit so the caller can classify the
# failure and decide whether a retry is worth offering.
wait_for_vllm_health() {
  local runtime_compose="$1" env_file="$2"
  local url="http://localhost:8000/health"
  local elapsed=0

  log "Waiting for vLLM to report healthy at $url (timeout: ${HEALTH_TIMEOUT_SECS}s)..."
  while (( elapsed < HEALTH_TIMEOUT_SECS )); do
    if curl -fsS -o /dev/null "$url" 2>/dev/null; then
      ok "vLLM is healthy after ${elapsed}s."
      return 0
    fi
    if [[ "$(docker compose --env-file "$env_file" -f "$runtime_compose" ps --format '{{.State}}' 2>/dev/null)" == "exited" ]]; then
      warn "vLLM container exited during startup."
      return 1
    fi
    sleep "$HEALTH_POLL_SECS"
    elapsed=$((elapsed + HEALTH_POLL_SECS))
  done

  warn "vLLM did not become healthy within ${HEALTH_TIMEOUT_SECS}s."
  return 1
}

# Failure classification ported from deploy_vllm.sh's classify_failure() —
# same log-pattern signatures, trimmed to the categories bootstrap.sh acts
# on (OOM triggers a retry offer below; the rest just sharpen the diagnosis).
classify_vllm_failure() {
  local runtime_compose="$1" env_file="$2" logs
  logs="$(docker compose --env-file "$env_file" -f "$runtime_compose" logs --no-color cogniware-inference-service 2>/dev/null || true)"

  if echo "$logs" | grep -qiE "CUDA out of memory|torch\.OutOfMemoryError|out of memory|cudaMalloc|cudaErrorMemoryAllocation"; then
    printf 'oom\n'
  elif echo "$logs" | grep -qiE "NCCL error|NCCL WARN.*fatal|ncclSystemError|ncclUnhandledCudaError"; then
    printf 'nccl\n'
  elif echo "$logs" | grep -qiE "failed to download|HTTPError.*huggingface|RepositoryNotFoundError|Model download failed"; then
    printf 'download\n'
  elif echo "$logs" | grep -qiE "libcuda\\.so\\.1|Failed to infer device type|0 active driver"; then
    printf 'driver\n'
  else
    printf 'unknown\n'
  fi
}

# Dumps recent logs, tears the stack down, and stops the run with a
# diagnosis-specific hint (ported from deploy_vllm.sh's fail_with_log_dump).
fail_vllm_launch() {
  local runtime_compose="$1" env_file="$2" category="$3"
  local hint=""
  case "$category" in
    oom)      hint="Lower VLLM_GPU_MEMORY_UTILIZATION and/or switch VLLM_KV_CACHE_DTYPE to fp8, or pick a profile with a higher TP." ;;
    nccl)     hint="Check inter-GPU topology/NVLink and that all GPUs are visible (nvidia-smi topo -m)." ;;
    download) hint="Check HF_TOKEN is valid and has access to the gated model on huggingface.co." ;;
    driver)   hint="Docker cannot see the NVIDIA driver in the container. Re-run: sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker" ;;
    *)        hint="See the log lines above for the specific error." ;;
  esac
  warn "---- last 100 lines of container logs (failure category: ${category}) ----"
  docker compose --env-file "$env_file" -f "$runtime_compose" logs --no-color --tail 100 2>/dev/null || true
  docker compose --env-file "$env_file" -f "$runtime_compose" down >/dev/null 2>&1 || true
  die "vLLM did not come up healthy. ${hint}
        Re-inspect with: docker compose --env-file $env_file -f $runtime_compose logs --tail 200"
}

launch_selected_profile() {
  if [[ ! -f "$selected_profile" ]]; then
    die "Selected profile not found: $selected_profile"
  fi
  if [[ -z "${selected_model_template:-}" ]]; then
    die "No model template selected"
  fi

  local runtime_compose="$SCRIPT_DIR/.runtime-compose.yaml"
  local runtime_env_file="$SCRIPT_DIR/.runtime-vllm.env"
  build_runtime_compose "$selected_profile" "$selected_model_template" "$runtime_compose"
  log "Runtime compose file: $runtime_compose"

  # Bounded recovery, ported from deploy_vllm.sh's retry flow: on a CUDA OOM
  # specifically (the one failure a config knob can actually fix), offer ONE
  # interactive retry with GPU memory utilization stepped down. Any other
  # failure category, an unattended run, or a second failure goes straight
  # to fail_vllm_launch — this is a safety net, not the full multi-option
  # recovery menu deploy_vllm.sh has.
  local attempt=1 max_attempts=2
  while :; do
    write_runtime_env_file "$runtime_env_file"
    log "Launch attempt ${attempt}/${max_attempts} (gpu_mem_util=${VLLM_GPU_MEMORY_UTILIZATION})"
    docker compose --env-file "$runtime_env_file" -f "$runtime_compose" up -d

    if wait_for_vllm_health "$runtime_compose" "$runtime_env_file"; then
      return 0
    fi

    local category
    category="$(classify_vllm_failure "$runtime_compose" "$runtime_env_file")"

    if (( attempt >= max_attempts )) || [[ "$category" != "oom" ]] || [[ "$YES" == "1" || ! -t 0 ]]; then
      [[ "$category" == "oom" && ( "$YES" == "1" || ! -t 0 ) ]] && warn "OOM detected but running unattended (--yes or no terminal) — not retrying automatically."
      fail_vllm_launch "$runtime_compose" "$runtime_env_file" "$category"
    fi

    local next_util
    next_util="$(awk -v v="$VLLM_GPU_MEMORY_UTILIZATION" 'BEGIN { n=v-0.05; if (n<0.50) n=0.50; printf "%.2f", n }')"
    read -rp "    CUDA OOM detected. Retry once with --gpu-memory-utilization ${VLLM_GPU_MEMORY_UTILIZATION} -> ${next_util}? [y/N]: " yn
    [[ "$yn" =~ ^[Yy]$ ]] || fail_vllm_launch "$runtime_compose" "$runtime_env_file" "$category"

    VLLM_GPU_MEMORY_UTILIZATION="$next_util"
    docker compose --env-file "$runtime_env_file" -f "$runtime_compose" down >/dev/null 2>&1 || true
    attempt=$((attempt + 1))
  done
}

# ---------------------------------------------------------------------------
# CUDA-on-PATH screening (Bhasker point 2)
#
# On these boxes CUDA is often already installed at /usr/local/cuda-X.Y but
# `nvcc --version` reports "not found" simply because PATH / LD_LIBRARY_PATH
# aren't set in the shell. We must NOT treat that as "CUDA missing" and reinstall.
# So before any install decision we look for an on-disk CUDA and, if found, put
# it on PATH for this session AND persist it to ~/.bashrc (+ ldconfig). Only if
# no CUDA exists on disk do we fall through to the installer.
# ---------------------------------------------------------------------------

# Echo the CUDA install dir on disk (resolved), or return 1 if none found.
_cuda_home_from_disk() {
  if [[ -x /usr/local/cuda/bin/nvcc ]]; then
    readlink -f /usr/local/cuda 2>/dev/null || echo /usr/local/cuda
    return 0
  fi
  local c
  c="$(ls -d /usr/local/cuda-*/ 2>/dev/null | sort -V | tail -n1)"
  if [[ -n "$c" && -x "${c}bin/nvcc" ]]; then
    printf '%s\n' "${c%/}"
    return 0
  fi
  return 1
}

# Put a CUDA home on PATH/LD_LIBRARY_PATH for this session and persist to ~/.bashrc.
_persist_cuda_env() {
  local cuda_home="$1"
  local binp="${cuda_home}/bin" libp="${cuda_home}/lib64"
  local bashrc="${HOME}/.bashrc"

  # current session
  case ":${PATH}:" in *":${binp}:"*) ;; *) export PATH="${PATH}:${binp}" ;; esac
  case ":${LD_LIBRARY_PATH:-}:" in *":${libp}:"*) ;; *) export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:${libp}" ;; esac
  hash -r 2>/dev/null || true   # forget cached command locations so nvcc resolves

  # persist for future login shells (idempotent)
  if [[ -w "$bashrc" || ! -e "$bashrc" ]] && ! grep -qs "cogniware-bootstrap CUDA" "$bashrc" 2>/dev/null; then
    {
      echo ""
      echo "# cogniware-bootstrap CUDA on PATH"
      echo "export PATH=\${PATH}:${binp}"
      echo "export LD_LIBRARY_PATH=\${LD_LIBRARY_PATH}:${libp}"
    } >> "$bashrc" 2>/dev/null && log "Persisted CUDA env to ${bashrc} (PATH, LD_LIBRARY_PATH)."
  fi
  sudo ldconfig 2>/dev/null || ldconfig 2>/dev/null || true
}

# Returns 0 if nvcc resolves (possibly after fixing PATH from an on-disk CUDA),
# 1 if no CUDA is installed on disk at all (caller may then install).
ensure_cuda_on_path() {
  if have nvcc && nvcc --version >/dev/null 2>&1; then
    return 0
  fi
  local cuda_home
  if cuda_home="$(_cuda_home_from_disk)"; then
    log "CUDA is installed at ${cuda_home} but nvcc was not on PATH — fixing PATH/LD_LIBRARY_PATH instead of reinstalling."
    _persist_cuda_env "$cuda_home"
    if have nvcc && nvcc --version >/dev/null 2>&1; then
      ok "nvcc now resolves: $(nvcc --version | awk '/release/{print $5,$6}' | tr -d ',')"
      return 0
    fi
  fi
  return 1
}

phase_0_cuda() {
  hr; log "Phase 0: CUDA environment setup"

  # Bhasker point 2: fix PATH FIRST. If CUDA is already installed, this makes
  # nvcc resolve and lets active_cuda_version() detect it, so cuda_setup_v2.sh
  # is told the active version and cleanly SKIPs instead of reinstalling.
  if ensure_cuda_on_path; then
    ok "Existing CUDA detected and on PATH — no reinstall needed."
  else
    log "No CUDA toolkit found on disk yet — the setup step may install one."
  fi

  [[ -f "$CUDA_SETUP_SCRIPT" ]] \
    || die "CUDA setup script not found at $CUDA_SETUP_SCRIPT. Place cuda_setup_v2.sh next to bootstrap.sh."

  # Offer the version menu only on an attended run that didn't already pin a
  # version via --cuda-version — --yes/--dry-run/no-tty runs keep the old
  # silent behavior (validate active, or fall back to CUDA_VERSION) so
  # unattended/CI usage is unaffected.
  if [[ "$CUDA_VERSION_EXPLICIT" != "1" && "$DRY_RUN" != "1" && "$YES" != "1" && -t 0 ]]; then
    choose_cuda_version_interactive
  fi

  resolve_target_cuda_version

  # Extra args for the cuda_setup_v2.sh subprocess. --align-driver is the
  # ONLY driver-change authorization bootstrap ever forwards, and only
  # because the user explicitly opted in (flag or menu). Note the machine
  # does NOT reboot mid-deploy: cuda_setup_v2.sh installs the driver, exits
  # asking for a reboot, and the gate below stops bootstrap with re-run
  # instructions instead of continuing on a half-upgraded box.
  local -a cuda_extra_args=()
  if [[ "$ALIGN_DRIVER" == "1" ]]; then
    # Guard against version drift between the two scripts: an older
    # cuda_setup_v2.sh rejects --align-driver with exit code 2 ("Unknown
    # argument") and the driver request silently goes nowhere. Fail loudly
    # here instead, with the fix.
    if bash "$CUDA_SETUP_SCRIPT" --help 2>/dev/null | grep -q -- '--align-driver'; then
      cuda_extra_args+=(--align-driver)
    else
      die "Driver alignment was requested, but $CUDA_SETUP_SCRIPT is an older version
        that does not support --align-driver. Update cuda_setup_v2.sh to the same
        release as this bootstrap.sh, then re-run."
    fi
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    would "run $CUDA_SETUP_SCRIPT --dry-run --cuda-version $TARGET_CUDA_VERSION ${cuda_extra_args[*]:-} as a subprocess (no reboot)"
    bash "$CUDA_SETUP_SCRIPT" --dry-run --cuda-version "$TARGET_CUDA_VERSION" ${cuda_extra_args[@]+"${cuda_extra_args[@]}"} </dev/null || true
    return 0
  fi

  log "Running CUDA setup (subprocess; bootstrap itself never reboots mid-deploy)..."
  local rc=0
  # Runs with stdin disconnected (see NO MID-DEPLOY REBOOT above), so
  # cuda_setup_v2.sh has no way to show its version menu — TARGET_CUDA_VERSION
  # (resolved above) is handed to it explicitly instead. If that version
  # requires a driver upgrade beyond what's currently installed, the helper
  # script will refuse (no tty, no --allow-driver-upgrade) and this phase
  # will report that below rather than silently rebooting mid-deploy.
  # Exception: with --align-driver (explicit user opt-in) the driver IS
  # installed — and the reboot gate below then stops the run cleanly.
  sudo COGNIWARE_VENV_DIR="$VENV_DIR" bash "$CUDA_SETUP_SCRIPT" --cuda-version "$TARGET_CUDA_VERSION" ${cuda_extra_args[@]+"${cuda_extra_args[@]}"} </dev/null || rc=$?


  # cuda_setup_v2.sh writes /etc/profile.d/cuda.sh and updates /usr/local/cuda,
  # but those only affect *new* shells — pick them up here so nvcc is findable
  # in this running process before we gate on it.
  [[ -f /etc/profile.d/cuda.sh ]] && source /etc/profile.d/cuda.sh 2>/dev/null || true
  [[ -d /usr/local/cuda/bin ]] && PATH="/usr/local/cuda/bin:$PATH"
  hash -r 2>/dev/null || true

  # If a CUDA install now exists on disk, persist its PATH/LD_LIBRARY_PATH to
  # ~/.bashrc so future shells (and future runs) find nvcc without this fixup.
  # (Idempotent — _persist_cuda_env only appends to ~/.bashrc once.)
  local _cuda_home=""
  if _cuda_home="$(_cuda_home_from_disk)"; then
    _persist_cuda_env "$_cuda_home"
  fi
  activate_project_venv

  # Driver-alignment reboot gate: when the user opted into alignment and the
  # driver was actually changed, cuda_setup_v2.sh purges the old cuda-*/
  # nvidia-* packages, installs the new driver, and defers the toolkit
  # install to the post-reboot run — so nvcc is EXPECTED to be missing here.
  # Stop with reboot-and-rerun instructions instead of the generic failure.
  if [[ "$ALIGN_DRIVER" == "1" ]] && ! { have nvcc && nvcc --version >/dev/null 2>&1; }; then
    die "Driver alignment for CUDA ${TARGET_CUDA_VERSION} was performed (or attempted) — a REBOOT is
        required before continuing, and bootstrap never reboots mid-deploy.
        Next steps:
          sudo reboot
          ./bootstrap.sh --cuda-version ${TARGET_CUDA_VERSION}    # completes the toolkit install + the rest of the deploy
        If the new driver misbehaves after the reboot, roll back with:
          sudo bash $CUDA_SETUP_SCRIPT --list-snapshots
          sudo bash $CUDA_SETUP_SCRIPT --rollback <snapshot-file>   # then reboot again
        Log: /var/log/cogniware-cuda-setup.log (subprocess exit code: $rc)"
  fi

  if have nvcc && nvcc --version >/dev/null 2>&1; then
    ok "CUDA toolkit ready: $(nvcc --version | awk '/release/{print $5,$6}' | tr -d ',')"
  else
    die "CUDA setup did not produce a working toolkit (nvcc not found; subprocess exit code: $rc).
        If it reported that a driver upgrade + reboot is required, that is NOT done mid-deploy.
        Run it manually, reboot if asked, then re-run bootstrap.sh:
          sudo bash $CUDA_SETUP_SCRIPT --check-only
          sudo bash $CUDA_SETUP_SCRIPT --allow-driver-upgrade   # only if you accept a driver change + reboot
        Log: /var/log/cogniware-cuda-setup.log"
  fi

  # nvcc resolving is not the same as "the version you explicitly asked for is
  # what's active" — e.g. a requested upgrade can be correctly declined (per
  # NO MID-DEPLOY REBOOT above) because it needs a newer driver, while the
  # OLD toolkit is still perfectly functional and would otherwise pass the
  # check above silently. Call that out explicitly so it's never mistaken
  # for the requested version having been installed.
  if [[ "$CUDA_VERSION_EXPLICIT" == "1" ]]; then
    local post_active=""
    post_active="$(active_cuda_version)"
    if [[ "$post_active" != "$TARGET_CUDA_VERSION" ]]; then
      warn "──────────────────────────────────────────────────────────────"
      warn "You requested CUDA ${TARGET_CUDA_VERSION}, but the active toolkit is still ${post_active:-none} (subprocess exit code: $rc)."
      warn "This usually means CUDA ${TARGET_CUDA_VERSION} needs a newer driver than is"
      warn "currently installed, and bootstrap.sh never upgrades drivers or"
      warn "reboots mid-deploy. To actually get CUDA ${TARGET_CUDA_VERSION}:"
      warn "    sudo bash $CUDA_SETUP_SCRIPT --cuda-version ${TARGET_CUDA_VERSION} --allow-driver-upgrade"
      warn "    sudo reboot   (if that command asks for one)"
      warn "    then re-run:  ./bootstrap.sh --cuda-version ${TARGET_CUDA_VERSION}"
      warn "Continuing this run with CUDA ${post_active:-none}."
      warn "──────────────────────────────────────────────────────────────"
    fi
  fi
}

# Pause between phases and ask the user to confirm before continuing.
# Skipped automatically in dry-run mode, --yes mode, or non-interactive runs.
confirm_next() {
  local next_phase="$1" description="$2"
  [[ "$DRY_RUN" == "1" || "$YES" == "1" || ! -t 0 ]] && return
  echo
  read -rp "    Continue to $next_phase — $description? [Y/n]: " yn
  if [[ "$yn" =~ ^[Nn]$ ]]; then
    warn "Stopped before $next_phase. Re-run from this phase when ready."
    exit 0
  fi
}

# ---------------------------------------------------------------------------
# Post-platform steps. Each is opt-in — picked via CLI flag (--deploy vllm,
# --aws, --quality, --perf) or interactively from post_platform_menu(). A
# failure in one optional step warns and continues so a long provisioning run
# is never lost to a single component.
# ---------------------------------------------------------------------------

# Interactive "what next?" menu. Shown only on a TTY when the user didn't
# already choose actions via flags (and not under --yes/--dry-run), so
# unattended runs behave exactly as before: platform baseline, then stop.
post_platform_menu() {
  echo
  log "The platform baseline is ready. What should run next on this box?"
  echo "      1) Nothing — stop here (platform prerequisites only)"
  echo "      2) Deploy the vLLM application   (needs HF_TOKEN; downloads the model)"
  echo "      3) AWS setup / registration      (SSM agent + S3 upload preparation)"
  echo "      4) Quality harness  — EvalQ      (LLM quality eval: metrics, judge, report)"
  echo "      5) Performance harness — AIPerf  (throughput/latency sweep + report)"
  echo
  local choice c
  read -rp "    Select one or more, space-separated (e.g. '2 3 5') [1]: " choice
  choice="${choice:-1}"
  for c in $choice; do
    case "$c" in
      1) ;;
      2) DEPLOY_TARGET="vllm" ;;
      3) RUN_AWS=1 ;;
      4) RUN_QUALITY=1 ;;
      5) RUN_PERF=1 ;;
      *) warn "Ignoring unknown menu choice: $c" ;;
    esac
  done
}

run_aws_setup_step() {
  hr
  log "AWS setup / registration"
  if [[ ! -f "$AWS_SETUP_SCRIPT" ]]; then
    warn "aws_setup.sh not found at $AWS_SETUP_SCRIPT — skipping."
    return 0
  fi
  # If the saved preference is already "enabled", run straight through — the
  # script then reports what is already in place (agent, registration) and
  # skips it with a notice. Otherwise (first run, or previously disabled)
  # force the wizard so an explicit selection is never silently skipped by an
  # old ENABLE_AWS_SETUP=false preference.
  local aws_args=()
  if ! grep -qs '^ENABLE_AWS_SETUP=true' "$SCRIPT_DIR/.cogniware/config.env"; then
    aws_args+=(--configure-aws)
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    would "run aws_setup.sh ${aws_args[*]:-}"
    return 0
  fi
  if ! bash "$AWS_SETUP_SCRIPT" "${aws_args[@]}"; then
    warn "AWS setup reported a problem — continuing with the remaining steps."
  fi
}

run_quality_harness() {
  hr
  log "Quality harness (EvalQ)"
  if [[ ! -f "$QUALITY_BOOTSTRAP" ]]; then
    warn "quality_bootstrap.sh not found at $QUALITY_BOOTSTRAP — skipping."
    return 0
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    would "run quality_bootstrap.sh --stage full --yes --auto"
    return 0
  fi
  local stage="full" pub=""
  if [[ "$YES" != "1" && -t 0 ]]; then
    echo "    Stages: check (probe only) | all (servers already up) | full (serve + prep + run)"
    read -rp "    Quality harness stage [full]: " stage
    stage="${stage:-full}"
    case "$stage" in
      check|prep|run|all|serve|full) ;;
      *) warn "Unknown stage '$stage' — using 'full'."; stage="full" ;;
    esac
    read -rp "    Publish quality results to S3? [y/N]: " pub
  fi
  local args=(--stage "$stage" --yes --auto)
  [[ "$pub" =~ ^[Yy]$ ]] && args+=(--publish s3)
  if ! bash "$QUALITY_BOOTSTRAP" "${args[@]}"; then
    warn "Quality harness failed — see its output above. Continuing."
  fi
}

run_perf_harness() {
  hr
  log "Performance harness (AIPerf)"
  if [[ ! -f "$PERF_BOOTSTRAP" ]]; then
    warn "perf_bootstrap.sh not found at $PERF_BOOTSTRAP — skipping."
    return 0
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    would "run perf_bootstrap.sh --stage all"
    return 0
  fi
  local args=(--stage all) mode="full" key="" pub=""
  if [[ "$YES" != "1" && -t 0 ]]; then
    read -rp "    Run mode — full sweep or quick smoke validation? [full/smoke] (full): " mode
    mode="${mode:-full}"
    [[ "$mode" == "smoke" ]] && args+=(--smoke)
    read -rp "    Endpoint API key (Enter to skip / use \$PERF_API_KEY): " key
    [[ -n "$key" ]] && args+=(--api-key "$key")
    read -rp "    Publish performance results to S3? [y/N]: " pub
    [[ "$pub" =~ ^[Yy]$ ]] && args+=(--publish s3)
  fi
  if ! bash "$PERF_BOOTSTRAP" "${args[@]}"; then
    warn "Performance harness failed — see its output above. Continuing."
  fi
}

usage() {
  cat <<EOF
Cogniware GPU bootstrap

Sets up the PLATFORM prerequisites on a GPU box (drivers, CUDA, Docker, NVIDIA
toolkit), then stops. Bringing up an APPLICATION (vLLM, which needs a Hugging
Face token and a model) is a SEPARATE, optional step you opt into with --deploy.

  Platform prerequisites (always): 0 CUDA setup   1 host prerequisites
  Application prerequisites (opt-in --deploy vllm): GPU profile + vLLM bring-up

Usage: ./bootstrap.sh [--deploy vllm] [--aws] [--quality] [--perf] [--dry-run] [--yes] [--check-only] [--configure-aws] [--cuda-version <ver>] [--align-driver] [--health-timeout secs] [--force] [--help]

  (no args)        Platform prerequisites — on an attended run (has a TTY, no
                   --yes/--dry-run), this includes an interactive CUDA version
                   menu (12.8-13.3) before Phase 0 — then an interactive menu
                   of optional next steps (vLLM / AWS / quality / performance).
                   Unattended runs (no TTY, or --yes) skip both menus and stop
                   after the platform baseline.
  --deploy vllm    After platform prep, also bring up the vLLM application.
  --aws            After platform prep, run AWS setup / SSM registration.
  --quality        After platform prep, run the EvalQ quality harness.
  --perf           After platform prep, run the AIPerf performance harness.
  --dry-run        Walk every step and print what WOULD happen, changing nothing.
  --yes            Skip the confirmation prompts (unattended runs).
  --check-only     With --deploy vllm: validate the vLLM plan but do not start it.
  --configure-aws  Force the AWS setup wizard (only in the application stage).
  --cuda-version   Explicitly request this CUDA version (12.8-13.3), even if a
                   different supported version is already active — e.g. to
                   upgrade 12.8 -> 13.1. Skips the interactive CUDA menu above.
                   Without this flag (and without a TTY, or with --yes/--dry-run),
                   an already-active supported version is left as-is (see
                   cuda_setup_v2.sh's idempotency rule). If the requested
                   version needs a newer driver than what's installed, this
                   phase reports that and stops rather than upgrading the
                   driver / rebooting mid-deploy — run cuda_setup_v2.sh
                   --allow-driver-upgrade manually first.
  --align-driver   Also upgrade the NVIDIA driver to the branch aligned with
                   the chosen CUDA version (12.8->570, 12.9->575, 13.x->580),
                   even when the current driver already meets that version's
                   minimum. This is the explicit driver-change authorization.
                   Never downgrades; no-op when already on (or newer than)
                   the aligned branch. If the driver IS changed, bootstrap
                   STOPS after Phase 0 with reboot-and-rerun instructions —
                   it never reboots mid-deploy. On attended runs the same
                   choice is offered interactively after the CUDA menu.
  --health-timeout Seconds to wait for vLLM's /health endpoint after launch (default: ${HEALTH_TIMEOUT_SECS}).
  --force          Bypass the VRAM feasibility check (see check_vram_feasibility).
  --help           Show this help.

Examples:
  ./bootstrap.sh                             # platform prep, then choose next steps
  ./bootstrap.sh --cuda-version 13.1         # platform prep, upgrading CUDA to 13.1
  ./bootstrap.sh --cuda-version 13.3 --align-driver   # CUDA + matching driver (stops for reboot if driver changes)
  HF_TOKEN=hf_xxx ./bootstrap.sh --deploy vllm       # platform prep + vLLM
  HF_TOKEN=hf_xxx ./bootstrap.sh --deploy vllm --yes
  ./bootstrap.sh --aws                       # platform prep + AWS/SSM registration
  ./bootstrap.sh --perf                      # platform prep + AIPerf benchmark
  ./bootstrap.sh --quality --perf            # both harnesses in one run

Common env-var overrides (export before running):
  HF_TOKEN=hf_xxx      Required ONLY for the vLLM application stage (gated model).
  CUDA_VERSION=12.8    CUDA version requested on a fresh box with no CUDA yet
                       (default: 12.8). Unlike --cuda-version, this does NOT
                       force an upgrade if a different supported version is
                       already active — use --cuda-version for that.
  CUDA_SETUP_SCRIPT=...  Path to cuda_setup_v2.sh (default: alongside bootstrap.sh)
  COGNIWARE_VENV_DIR=... Local Python venv path (default: ./venv)
  DRY_RUN=1            Same as --dry-run

Supported CUDA versions: ${CUDA_SUPPORTED_VERSIONS[*]}

Run a single step standalone (testing):
  ./phase_1_prereqs.sh
EOF
}

main() {
  local CHECK_ONLY=0
  local DEPLOY_TARGET=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --deploy)
        DEPLOY_TARGET="${2:-}"
        [[ -n "$DEPLOY_TARGET" ]] || die "--deploy needs a target name (e.g. --deploy vllm)"
        shift 2
        continue
        ;;
      --deploy=*) DEPLOY_TARGET="${1#*=}" ;;
      --dry-run) DRY_RUN=1 ;;
      --yes|-y)  YES=1 ;;
      --check-only) CHECK_ONLY=1 ;;
      --health-timeout)
        [[ -n "${2:-}" ]] || die "--health-timeout needs a seconds value"
        HEALTH_TIMEOUT_SECS="$2"
        shift 2
        continue
        ;;
      --configure-aws) CONFIGURE_AWS=1 ;;
      --aws) RUN_AWS=1 ;;
      --quality) RUN_QUALITY=1 ;;
      --perf) RUN_PERF=1 ;;
      --cuda-version)
        [[ -n "${2:-}" ]] || die "--cuda-version needs a value (e.g. --cuda-version 13.1)"
        CUDA_VERSION="$2"
        CUDA_VERSION_EXPLICIT=1
        shift 2
        continue
        ;;
      --cuda-version=*)
        CUDA_VERSION="${1#*=}"
        CUDA_VERSION_EXPLICIT=1
        ;;
      --align-driver) ALIGN_DRIVER=1 ;;
      --force) FORCE=1 ;;
      -h|--help) usage; exit 0 ;;
      *) die "Unknown argument: $1 (try --help)" ;;
    esac
    shift
  done

  if [[ "$CUDA_VERSION_EXPLICIT" == "1" ]] && ! is_supported_cuda_version "$CUDA_VERSION"; then
    die "Unsupported --cuda-version '$CUDA_VERSION'. Supported: ${CUDA_SUPPORTED_VERSIONS[*]}"
  fi

  # Only the vLLM application target exists today. A typo shouldn't run a
  # half-configured box, so validate up front.
  if [[ -n "$DEPLOY_TARGET" && "$DEPLOY_TARGET" != "vllm" ]]; then
    die "Unknown deploy target '$DEPLOY_TARGET'. Supported: vllm.
        Run with no --deploy to set up the platform prerequisites only."
  fi

  # Export so subprocess scripts (profile_loader.sh, gpu_detector.sh,
  # aws_setup.sh) invoked via `bash "$SCRIPT"` see the same DRY_RUN this
  # process resolved from --dry-run/env, instead of silently defaulting to 0
  # and making real changes during a dry run.
  export DRY_RUN

  ensure_python_environment

  hr
  log "Cogniware GPU bootstrap"
  [[ "$DRY_RUN" == "1" ]] && warn "DRY-RUN MODE — no changes will be made; read-only checks still run."
  [[ "$CHECK_ONLY" == "1" ]] && warn "CHECK-ONLY MODE — vLLM will not be started."
  if [[ -n "$DEPLOY_TARGET" ]]; then
    log "Mode: platform prerequisites, then bring up the '$DEPLOY_TARGET' application."
  elif [[ "$RUN_AWS" == "1" || "$RUN_QUALITY" == "1" || "$RUN_PERF" == "1" ]]; then
    log "Mode: platform prerequisites, then the selected optional steps."
  else
    log "Mode: platform prerequisites first — optional next steps (vLLM, AWS, harnesses) are offered afterward."
  fi

  # ===========================================================================
  # STAGE 1 — PLATFORM PREREQUISITES (always runs).
  # Drivers, CUDA, Docker, NVIDIA toolkit — everything needed to run
  # containerized GPU workloads. This is the platform baseline and needs NO
  # application token or model. Fully non-interactive: it auto-approves installs
  # and never stops for a keypress.
  # ===========================================================================
  ASSUME_YES=1            # auto-approve installs during platform prep (see common.sh)
  phase_0_cuda
  phase_a_prereqs
  ASSUME_YES=0

  hr
  ok "Platform ready — drivers, CUDA, and host prerequisites are in place."

  # Decide what runs next. Explicit flags win. Otherwise an interactive run
  # gets the selection menu; unattended runs (--yes, --dry-run, or no TTY)
  # keep the old behavior and stop here at the platform baseline.
  if [[ -z "$DEPLOY_TARGET" && "$RUN_AWS" == "0" && "$RUN_QUALITY" == "0" && "$RUN_PERF" == "0" ]]; then
    if [[ "$DRY_RUN" != "1" && "$YES" != "1" && -t 0 ]]; then
      post_platform_menu
    fi
  fi

  # Default stop point: platform prep only. Everything else (vLLM + its
  # HF_TOKEN/model, AWS registration, the harnesses) is a SEPARATE, optional
  # step — an application prerequisite, not a platform prerequisite.
  if [[ -z "$DEPLOY_TARGET" && "$RUN_AWS" == "0" && "$RUN_QUALITY" == "0" && "$RUN_PERF" == "0" ]]; then
    echo "    This is the platform baseline. Optional next steps (each opt-in):"
    echo "        HF_TOKEN=hf_xxx ./bootstrap.sh --deploy vllm   # vLLM application"
    echo "        ./bootstrap.sh --aws                           # AWS/SSM registration"
    echo "        ./bootstrap.sh --quality                       # EvalQ quality harness"
    echo "        ./bootstrap.sh --perf                          # AIPerf performance harness"
    hr
    return 0
  fi

  # ===========================================================================
  # STAGE 2 — SELECTED OPTIONAL STEPS.
  # vLLM application first (HF token, GPU profile, container bring-up), then
  # AWS registration, then the harnesses (quality, then performance).
  # ===========================================================================
  if [[ "$DEPLOY_TARGET" == "vllm" ]]; then

  hr
  log "Application bring-up: $DEPLOY_TARGET"

  ensure_hf_token

  detect_gpu_profile
  choose_model
  load_profiles
  choose_profile
  check_vram_feasibility

  if [[ "$DRY_RUN" == "1" ]]; then
    ok "Dry-run mode: selected profile would be $(basename "$selected_profile")."
  elif [[ "$CHECK_ONLY" == "1" ]]; then
    ok "Check-only mode: selected profile is $(basename "$selected_profile"). No container started."
  else
    launch_selected_profile
    # Companion AWS prep after a real launch (legacy behavior) — unless the
    # user explicitly selected the AWS step, which then runs once, after this
    # block, via run_aws_setup_step.
    if [[ "$RUN_AWS" != "1" && -f "$AWS_SETUP_SCRIPT" ]]; then
      if [[ "$CONFIGURE_AWS" == "1" ]]; then
        bash "$AWS_SETUP_SCRIPT" --configure-aws
      else
        bash "$AWS_SETUP_SCRIPT"
      fi
    fi
  fi

  hr
  if [[ "$DRY_RUN" == "1" ]]; then
    ok "Dry-run complete — nothing was changed. Re-run without --dry-run to execute."
  elif [[ "$CHECK_ONLY" == "1" ]]; then
    ok "Check-only complete — vLLM plan validated; no container started."
  else
    ok "vLLM application deployment complete."
    echo "    Health        : http://localhost:8000/health"
    echo "    OpenAI API    : http://localhost:8000/v1/chat/completions"
  fi
  hr

  fi  # end of the --deploy vllm block

  # Remaining selected steps, in order: AWS registration, quality, performance.
  if [[ "$RUN_AWS" == "1" ]]; then run_aws_setup_step; fi
  if [[ "$RUN_QUALITY" == "1" ]]; then run_quality_harness; fi
  if [[ "$RUN_PERF" == "1" ]]; then run_perf_harness; fi

  hr
  ok "All selected steps finished."
  hr
}

main "$@"
