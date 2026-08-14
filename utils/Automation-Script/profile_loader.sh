#!/usr/bin/env bash
# profile_loader.sh — robust vLLM profile discovery & validation

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${SCRIPT_DIR}"
CONFIG_ROOT="${ROOT_DIR}/configs"

source "$SCRIPT_DIR/common.sh"
ensure_python_environment

usage() {
  log "Usage: $0 <GPU_TYPE> <GPU_COUNT>"
  log "Example: $0 H100 2"
  exit 1
}

log() { echo "$@" >&2; }
err() { echo "ERROR: $@" >&2; }

if [ "$#" -lt 2 ]; then
  usage
fi

GPU_TYPE="$1"
GPU_COUNT="$2"

folder_name="${GPU_COUNT}x${GPU_TYPE}"
profile_dir="${CONFIG_ROOT}/${folder_name}"

log "Searching profile directory:${profile_dir}"

if [ -d "${profile_dir}" ]; then
  log "Directory exists ✓"
else
  log "Directory missing ✗"
  available=()
  if [ -d "${CONFIG_ROOT}" ]; then
    for d in "${CONFIG_ROOT}"/*/; do
      [ -d "${d%/}" ] || continue
      available+=("$(basename "${d%/}")")
    done
  fi
  if [ ${#available[@]} -eq 0 ]; then
    log "Available GPU profile folders: (none found)"
  else
    printf 'Available GPU profile folders:' >&2
    for v in "${available[@]}"; do printf '%s' "$v" >&2; done
    printf '\n' >&2
  fi
  log "GPU detected:${GPU_TYPE}"
  log "Count:${GPU_COUNT}"
  log "Expected folder:${CONFIG_ROOT}/${folder_name}"
  log "Absolute path:${profile_dir}"
  log "Exists:NO"
  log "YAML files:0"
  log "Loaded profiles:0"
  exit 2
fi

shopt -s nullglob
yaml_files=("${profile_dir}"/*.yaml "${profile_dir}"/*.yml)
shopt -u nullglob

if [ ${#yaml_files[@]} -eq 0 ]; then
  log "Directory found. No YAML profiles available."
  log "GPU detected:${GPU_TYPE}"
  log "Count:${GPU_COUNT}"
  log "Expected folder:${CONFIG_ROOT}/${folder_name}"
  log "Absolute path:${profile_dir}"
  log "Exists:YES"
  log "YAML files:0"
  log "Loaded profiles:0"
  exit 3
fi

validate_yaml() {
  local file="$1"
  if python_cmd -c "import yaml" >/dev/null 2>&1; then
    python_cmd -c "import sys,yaml; yaml.safe_load(open(sys.argv[1]));" "$file" >/dev/null 2>&1 && return 0 || return 1
  fi
  if grep -Eiq '^\s*services\s*:' "$file" && (grep -Eiq '^\s*command\s*:' "$file" || grep -Eiq '^\s*environment\s*:' "$file"); then
    return 0
  fi
  return 1
}

extract_profile_meta() {
  local file="$1"
  local tp dp recommended
  tp=""
  dp=""
  recommended="false"

  if python_cmd -c "import yaml" >/dev/null 2>&1; then
    read -r tp dp recommended <<EOF
$(python_cmd - "$file" 2>/dev/null <<'PY'
import sys, yaml, re
f=sys.argv[1]
data = yaml.safe_load(open(f)) or {}
recommended = bool(data.get('recommended', False))
tp=None
dp=None
services = data.get('services') if isinstance(data, dict) else None
if isinstance(services, dict):
    for name, svc in services.items():
        if isinstance(svc, dict):
            env = svc.get('environment')
            if isinstance(env, dict):
                tp = env.get('VLLM_TP_SIZE') or env.get('VLLM_TENSOR_PARALLEL_SIZE')
                dp = env.get('VLLM_DP_SIZE') or env.get('VLLM_DATA_PARALLEL_SIZE')
            elif isinstance(env, list):
                for e in env:
                    if isinstance(e, str) and '=' in e:
                        k,v = e.split('=',1)
                        if k.strip()=='VLLM_TP_SIZE': tp=v.strip()
                        if k.strip()=='VLLM_DP_SIZE': dp=v.strip()
            cmd = svc.get('command')
            if cmd and isinstance(cmd, (list, str)):
                text = ' '.join(cmd) if isinstance(cmd, list) else cmd
                m = re.search(r'--tensor-parallel-size\s+(\d+)', text)
                if m: tp = tp or m.group(1)
                m = re.search(r'--data-parallel-size\s+(\d+)', text)
                if m: dp = dp or m.group(1)
        if tp and dp:
            break
print('{} {} {}'.format(tp or '', dp or '', 'true' if recommended else 'false'))
PY
)
EOF
  fi

  if [ -z "${tp-}" ] || [ -z "${dp-}" ]; then
    tp=$(grep -Eo 'VLLM_TP_SIZE\s*[:=]\s*[0-9]+' "$file" | head -n1 | grep -Eo '[0-9]+' || true)
    dp=$(grep -Eo 'VLLM_DP_SIZE\s*[:=]\s*[0-9]+' "$file" | head -n1 | grep -Eo '[0-9]+' || true)
    if [ -z "$tp" ]; then
      tp=$(grep -Eo '--tensor-parallel-size\s+[0-9]+' "$file" | head -n1 | grep -Eo '[0-9]+' || true)
    fi
    if [ -z "$dp" ]; then
      dp=$(grep -Eo '--data-parallel-size\s+[0-9]+' "$file" | head -n1 | grep -Eo '[0-9]+' || true)
    fi
    if grep -Eiq '^\s*recommended\s*:\s*true\s*$' "$file"; then
      recommended=true
    else
      recommended=false
    fi
  fi

  echo "$tp $dp $recommended"
}

loaded=()
loaded_tp=()
loaded_dp=()
loaded_rec=()
invalid_count=0
recommended_seen=0

for f in "${yaml_files[@]}"; do
  absf="$(cd "$(dirname "$f")" && pwd)/$(basename "$f")"
  if ! validate_yaml "$absf"; then
    log "Skipping invalid YAML: ${absf}"
    invalid_count=$((invalid_count+1))
    continue
  fi
  read -r tp dp rec <<<"$(extract_profile_meta "$absf")"
  tp=${tp:-0}
  dp=${dp:-0}
  rec=${rec:-false}
  if [ "$rec" = "true" ] && [ $recommended_seen -eq 0 ]; then
    is_default=true
    recommended_seen=1
  else
    is_default=false
    if [ "$rec" = "true" ] && [ $recommended_seen -eq 1 ]; then
      log "Warning: multiple recommended profiles found; treating first as recommended and skipping recommendation on ${absf}"
    fi
  fi
  loaded+=("$absf")
  loaded_tp+=("$tp")
  loaded_dp+=("$dp")
  loaded_rec+=("$is_default")
done

loaded_count=${#loaded[@]}
total_yaml=${#yaml_files[@]}

log "GPU detected:${GPU_TYPE}"
log "Count:${GPU_COUNT}"
log "Expected folder:${CONFIG_ROOT}/${folder_name}"
log "Absolute path:${profile_dir}"
log "Exists:YES"
log "YAML files:${total_yaml}"
log "Loaded profiles:${loaded_count}"

if [ $loaded_count -eq 0 ]; then
  log "No valid profiles found in ${profile_dir}. See above diagnostics."
  exit 4
fi

for i in "${!loaded[@]}"; do
  echo "${loaded[$i]}|${loaded_tp[$i]}|${loaded_dp[$i]}|${loaded_rec[$i]}"
done

exit 0

