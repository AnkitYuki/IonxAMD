#!/usr/bin/env bash
# gpu_detector.sh — detect NVIDIA GPU type and count for vLLM profile selection

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_TYPE_OVERRIDE="${GPU_TYPE_OVERRIDE:-}"
GPU_COUNT_OVERRIDE="${GPU_COUNT_OVERRIDE:-}"
GPU_TYPE=""
GPU_COUNT=""

normalize_gpu_type() {
  local raw="$1"
  case "$raw" in
    *H100*) printf '%s' "H100" ;;
    *H200*) printf '%s' "H200" ;;
    *)      printf '%s' "UNKNOWN" ;;
  esac
}

# Detect GPU type and count from nvidia-smi, with optional overrides.
detect_gpus() {
  if [[ -n "$GPU_TYPE_OVERRIDE" && -n "$GPU_COUNT_OVERRIDE" ]]; then
    GPU_TYPE="$GPU_TYPE_OVERRIDE"
    GPU_COUNT="$GPU_COUNT_OVERRIDE"
    return 0
  fi

  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 1
  fi

  local names
  names=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)
  if [[ -z "$names" ]]; then
    return 1
  fi

  GPU_COUNT=$(echo "$names" | wc -l | tr -d ' ')
  local raw_first
  raw_first=$(echo "$names" | head -n1)
  GPU_TYPE=$(normalize_gpu_type "$raw_first")

  local distinct
  distinct=$(echo "$names" | sort -u | wc -l | tr -d ' ')
  if [[ "$distinct" -ne 1 ]]; then
    printf '[WARN] Mixed GPU models detected. Using first reported model (%s) for profile selection.\n' "$GPU_TYPE" >&2
  fi

  if [[ "$GPU_TYPE" == "UNKNOWN" ]]; then
    return 2
  fi
  return 0
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  if detect_gpus; then
    printf '%s %s\n' "$GPU_TYPE" "$GPU_COUNT"
  else
    exit 1
  fi
fi

