#!/usr/bin/env bash
# gpu_profiles.sh
#
# TP/DP profile resolution for the Cogniware vLLM automation layer.
#
# Philosophy: Detect -> Validate -> Decide -> Launch. Never assume.
#
# Curated profiles are standardized configs we've explicitly chosen
# (e.g. throughput-optimized 8-GPU layouts). Anything not explicitly
# listed falls back to the DEFAULT rule:
#
#       TP = GPU_COUNT, DP = 1
#
# i.e. pure tensor parallelism across all visible GPUs, no
# data-parallel replication. This is the correct default for
# low-GPU-count nodes (1x/2x/4x) where there usually isn't enough
# hardware to host more than one full model replica anyway.
#
# Format: "<GPU_TYPE>:<GPU_COUNT>" -> "<TP>:<DP>"

declare -A TP_DP_PROFILES=(
  ["H100:8"]="2:4"
  ["H200:8"]="2:4"
)

# resolve_tp_dp <gpu_type> <gpu_count>
# Echoes "<TP> <DP>" on stdout. Always succeeds (falls back to default).
resolve_tp_dp() {
  local gpu_type="$1"
  local gpu_count="$2"
  local key="${gpu_type}:${gpu_count}"
  local profile="${TP_DP_PROFILES[$key]:-}"

  if [[ -n "$profile" ]]; then
    echo "${profile%%:*} ${profile##*:}"
  else
    # Default rule: full tensor parallelism, no DP replication.
    echo "${gpu_count} 1"
  fi
}

# is_curated_profile <gpu_type> <gpu_count>
# Returns 0 if a standardized (non-default) profile exists for this
# combination, 1 if we're falling back to the default rule. Used
# purely for logging clarity ("applied standard profile" vs
# "applied default profile").
is_curated_profile() {
  local key="${1}:${2}"
  [[ -n "${TP_DP_PROFILES[$key]:-}" ]]
}

# normalize_gpu_type <raw_nvidia_smi_name>
# nvidia-smi reports names like "NVIDIA H100 80GB HBM3" or
# "NVIDIA H200". We normalize to a short token used as the profile
# table key. Unknown GPUs return "UNKNOWN" rather than guessing.
normalize_gpu_type() {
  local raw="$1"
  case "$raw" in
    *H100*) echo "H100" ;;
    *H200*) echo "H200" ;;
    *)      echo "UNKNOWN" ;;
  esac
}

