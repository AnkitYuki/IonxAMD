#!/usr/bin/env bash
# common.sh — shared config defaults and helpers, sourced by every phase script

# ===========================================================================
# CONFIG — override any of these by exporting before running, e.g.
#   export CONFIG=4xH100
# ===========================================================================
HELIOS_DIR="${HELIOS_DIR:-$HOME/helios}"
CONFIG="${CONFIG:-auto}"
HF_TOKEN="${HF_TOKEN:-}"

COMMON_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_DIR="${SCRIPT_DIR:-$COMMON_SCRIPT_DIR}"
VENV_DIR="${VENV_DIR:-$SCRIPT_DIR/venv}"
REQUIREMENTS_FILE="${REQUIREMENTS_FILE:-$SCRIPT_DIR/requirements.txt}"

REPO_URL="${REPO_URL:-}"
PACKAGE_URL="${PACKAGE_URL:-}"
PACKAGE_ZIP="${PACKAGE_ZIP:-$HOME/cogniware-deployment.zip}"

VCN_API_KEY="${VCN_API_KEY:-}"
VCN_API_KEY_VARNAME="${VCN_API_KEY_VARNAME:-HELIOS_VCN_API_KEY}"   # TODO confirm real name

# Router image selection (used by Phase 5's CUDA compatibility check).
# HELIOS_VCN_IMAGE, if set, overrides everything and is passed straight through.
# Otherwise Phase 5 builds <REPO>:<tag> from the nearest supported CUDA tag.
HELIOS_VCN_IMAGE="${HELIOS_VCN_IMAGE:-}"
HELIOS_VCN_REPO="${HELIOS_VCN_REPO:-bncogniware/helios-vcn14.0}"
# Tags the router image is actually published for. UPDATE THIS when new images
# are released. (Long-term: read this from the package instead of hardcoding.)
HELIOS_SUPPORTED_CUDA_TAGS="${HELIOS_SUPPORTED_CUDA_TAGS:-cuda12.8 cuda12.9 cuda13.0 cuda13.1 cuda13.2 cuda13.3}"

DRY_RUN="${DRY_RUN:-0}"
PULL_IMAGES="${PULL_IMAGES:-1}"
DO_PROMPT_TEST="${DO_PROMPT_TEST:-1}"
MODEL="${MODEL:-meta-llama/Llama-3.3-70B-Instruct}"
ROUTER_URL="${ROUTER_URL:-http://127.0.0.1:8080}"

HEALTH_TIMEOUT_SECS="${HEALTH_TIMEOUT_SECS:-2700}"
HEALTH_POLL_SECS="${HEALTH_POLL_SECS:-15}"

# vLLM runtime tuning knobs. configs/models/*.yaml reference these via bare
# ${VAR} substitution (no compose-level default), so they MUST be set before
# `docker compose up` runs against a runtime compose file built from those
# templates, or every flag they feed (--gpu-memory-utilization etc.) becomes
# an empty string and vLLM fails to start. bootstrap.sh writes these into a
# generated --env-file at launch time (see launch_selected_profile).
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.90}"
VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-32768}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-64}"
VLLM_KV_CACHE_DTYPE="${VLLM_KV_CACHE_DTYPE:-fp8}"

MIN_DOCKER_MAJOR=24
MIN_COMPOSE_MAJOR=2
MIN_COMPOSE_MINOR=20

# ===========================================================================
# Logging helpers
# ===========================================================================
if [[ -t 1 ]]; then
  C_RED=$'\033[31m'; C_GRN=$'\033[32m'; C_YEL=$'\033[33m'; C_BLU=$'\033[34m'; C_RST=$'\033[0m'
else
  C_RED=""; C_GRN=""; C_YEL=""; C_BLU=""; C_RST=""
fi
log()   { printf '%s[ * ]%s %s\n' "$C_BLU" "$C_RST" "$*"; }
ok()    { printf '%s[ OK]%s %s\n' "$C_GRN" "$C_RST" "$*"; }
warn()  { printf '%s[ ! ]%s %s\n' "$C_YEL" "$C_RST" "$*" >&2; }
die()   { printf '%s[ERR]%s %s\n' "$C_RED" "$C_RST" "$*" >&2; exit 1; }
hr()    { printf '%s\n' "----------------------------------------------------------------------"; }
would() { printf '%s[DRY]%s would: %s\n' "$C_YEL" "$C_RST" "$*"; }

have() { command -v "$1" >/dev/null 2>&1; }

python_cmd() {
  if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    "${VIRTUAL_ENV}/bin/python" "$@"
  elif have python; then
    python "$@"
  elif have python3; then
    python3 "$@"
  else
    die "No Python interpreter available"
  fi
}

ensure_python_environment() {
  local venv_activate="$VENV_DIR/bin/activate"
  local venv_python="$VENV_DIR/bin/python"
  local venv_python_path

  if [[ "$DRY_RUN" == "1" ]]; then
    would "Create/validate Python virtual environment at $VENV_DIR"
    return 0
  fi

  if ! have python3; then
    die "python3 is required to create and use the virtual environment"
  fi

  if [[ ! -x "$venv_python" ]]; then
    log "Creating Python virtual environment at $VENV_DIR"
    # A hardcoded /tmp/cogniware-venv.err is a collision hazard on shared
    # boxes: if a previous run (possibly as a different user, e.g. root via
    # sudo) already created that file, a later non-root run can't open it
    # for writing and dies with "Permission denied" before venv creation
    # even gets a chance to fail on its own. mktemp gives every run/user its
    # own file.
    local venv_err_log
    venv_err_log="$(mktemp "${TMPDIR:-/tmp}/cogniware-venv.XXXXXX.err")"
    if ! python3 -m venv "$VENV_DIR" 2>"$venv_err_log"; then
      if command -v apt-get >/dev/null 2>&1 && ! dpkg -s python3-venv >/dev/null 2>&1; then
        log "Installing python3-venv package"
        sudo apt-get update >/dev/null 2>&1 || true
        sudo apt-get install -y python3-venv >/dev/null 2>&1 || true
        python3 -m venv "$VENV_DIR" 2>"$venv_err_log" || { cat "$venv_err_log" >&2 || true; die "Failed to create Python virtual environment at $VENV_DIR"; }
      else
        cat "$venv_err_log" >&2 || true
        die "Failed to create Python virtual environment at $VENV_DIR"
      fi
    fi
    rm -f "$venv_err_log" 2>/dev/null || true
  fi

  # shellcheck disable=SC1091
  source "$venv_activate"
  export VIRTUAL_ENV
  export PATH="$VIRTUAL_ENV/bin:$PATH"

  venv_python_path="$(command -v python || true)"
  if [[ "$venv_python_path" != "$VENV_DIR/bin/python" ]]; then
    die "Virtual environment activation failed. Expected python at $VENV_DIR/bin/python but found $venv_python_path"
  fi
  printf '[OK] Virtual environment active\n'

  python_cmd -m pip install --upgrade pip setuptools wheel >/dev/null 2>&1 || true
  if [[ -f "$REQUIREMENTS_FILE" ]]; then
    python_cmd -m pip install -r "$REQUIREMENTS_FILE" >/dev/null 2>&1 || true
  fi
  python_cmd -m pip install PyYAML requests >/dev/null 2>&1 || true

  if ! python_cmd - <<'PY' >/dev/null 2>&1
import sys
import yaml
import requests
print(sys.executable)
PY
  then
    die "Python dependency verification failed"
  fi
  printf '[OK] PyYAML installed\n'
  printf '[OK] Python dependencies verified\n'
}

# Prompt user to install or upgrade a tool; run the named function if they agree.
# verb defaults to "Install"; pass "Upgrade" for version-bump prompts.
# In dry-run mode, prints what would happen and returns without acting.
# Dies if the user declines or if there is no terminal to prompt.
_prompt_and_install() {
  local desc="$1" fn="$2" verb="${3:-Install}"
  if [[ "$DRY_RUN" == "1" ]]; then
    would "${verb} $desc"
    return
  fi
  # Non-interactive mode (prep stage, or --yes): auto-approve and proceed.
  if [[ "${ASSUME_YES:-0}" == "1" || "${YES:-0}" == "1" ]]; then
    log "${verb} $desc (auto-approved)"
    "$fn"
    return
  fi
  if [[ ! -t 0 ]]; then
    die "$desc: no terminal available. ${verb} it manually and re-run."
  fi
  read -rp "    ${verb} $desc? [y/N]: " yn
  [[ "$yn" =~ ^[Yy]$ ]] || die "Aborting — $desc not resolved."
  "$fn"
}


