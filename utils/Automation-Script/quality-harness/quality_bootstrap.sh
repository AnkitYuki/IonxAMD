#!/usr/bin/env bash
#
# quality_bootstrap.sh
# Hands-free bootstrap for the GenAI EvalQ quality harness.
#
# Same shape as the Helios prep / opt-in deploy split:
#   check : probe the inference and judge endpoints, report what is live. No changes.
#   prep  : venv, deps, model warm-up, endpoint health gates. No eval, no side effects.
#   run   : the eval itself, non-interactive.
#   all   : prep then run.
#
# Publishing (S3, Grafana) is opt-in via --publish and is off by default,
# so a plain run never needs sudo or AWS creds.
#
# Endpoints are read from app/config.yaml so the health gate checks the exact
# URLs the harness will use. Env vars below only set fallbacks.

set -euo pipefail

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# SCRIPT_DIR is wherever this file sits. The repo is either already here
# (app/ is a sibling) or it gets cloned in by ensure_repo(). Logs and the
# venv live next to the script so they survive a re-clone.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="${EVALQ_WORKDIR:-$SCRIPT_DIR}"
LOG_DIR="${WORKDIR}/logs"
VENV_DIR="${WORKDIR}/.venv"

# Set by ensure_repo() once the repo location is known.
REPO_ROOT=""
APP_DIR=""
CONFIG_FILE=""

# ---------------------------------------------------------------------------
# Defaults (all overridable by env or flags)
# ---------------------------------------------------------------------------
REPO_URL="${EVALQ_REPO_URL:-https://github.com/AnkitYuki/bmtest-scripts.git}"
UPDATE_REPO="no"        # --update to git pull an existing checkout
HOST_OVERRIDE=""        # --host <ip> to rewrite the endpoints in config.yaml

FALLBACK_HOST="${EVALQ_HOST:-10.4.10.75}"
FALLBACK_INFER_PORT="${EVALQ_INFER_PORT:-6080}"
FALLBACK_JUDGE_PORT="${EVALQ_JUDGE_PORT:-5080}"

DATASET="${EVALQ_DATASET:-datasets/alpaca_squad_format.json}"
NPROMPTS="${EVALQ_NPROMPTS:-5}"
RUN_PREFIX="${EVALQ_PREFIX:-cw-ngpu-q}"

# Set to "yes" (or pass --yes) to confirm __METADATA__.json is current.
# This replaces the interactive read prompt in the old run.sh.
METADATA_CONFIRMED="${METADATA_CONFIRMED:-no}"

HEALTH_RETRIES="${EVALQ_HEALTH_RETRIES:-30}"
HEALTH_INTERVAL="${EVALQ_HEALTH_INTERVAL:-5}"

# Auto-detect: find live vLLM servers and write their host/ports into config.
AUTO_DETECT="no"                                   # --auto
AUTO_HOST="${EVALQ_AUTO_HOST:-127.0.0.1}"          # where to look for servers
WRITE_CONFIG="no"                                  # --write-config

# serve stage: start the vLLM server(s) locally, then auto-configure.
SERVE_INFER_PORT="${EVALQ_INFER_PORT:-6080}"
SERVE_JUDGE_PORT="${EVALQ_JUDGE_PORT:-5080}"
SERVE_INFER_MODEL="${EVALQ_INFER_MODEL:-meta-llama/Meta-Llama-3-8B-Instruct}"
# Judge model. Default is the Mistral-7B judge on its own server. If you set
# it equal to the inference model, one server serves both roles automatically.
JUDGE_MODEL="${EVALQ_JUDGE_MODEL:-mistralai/Mistral-7B-Instruct-v0.2}"
INFER_GPU="${EVALQ_INFER_GPU:-0}"
JUDGE_GPU="${EVALQ_JUDGE_GPU:-1}"
GPU_MEM_FRACTION="${EVALQ_GPU_MEM:-0.85}"
# Remember which of these the user set explicitly. Auto GPU placement only
# overrides the ones left at their defaults.
INFER_GPU_SET="${EVALQ_INFER_GPU:+yes}"
JUDGE_GPU_SET="${EVALQ_JUDGE_GPU:+yes}"
GPU_MEM_SET="${EVALQ_GPU_MEM:+yes}"
# Cap each model's context so KV-cache reservation is small and predictable.
# This is what lets two models share one card without cache-block failures.
MAX_MODEL_LEN="${EVALQ_MAX_MODEL_LEN:-8192}"
VLLM_VENV="${EVALQ_VLLM_VENV:-$WORKDIR/vllm-venv}"

# vLLM version. Empty by default, which means: on a bare machine, install the
# CURRENT vllm and let it pull a matching torch/transformers. This is the
# portable default. Set EVALQ_VLLM_VERSION only to pin a specific version on a
# box with an old driver where the latest wheel is too new (e.g. 0.10.1.1 was
# needed on a driver-570 / CUDA-12.8 box). Reuse-first (resolve_vllm_python)
# means most machines never install anything here at all.
VLLM_VERSION="${EVALQ_VLLM_VERSION:-}"
TRANSFORMERS_VERSION="${EVALQ_TRANSFORMERS_VERSION:-}"

STAGE="all"
PUBLISH=""
RUN_ID=""

# Resolved at runtime from config.yaml
INFER_BASE=""
JUDGE_BASE=""
VLLM_PY=""   # interpreter that can run vLLM (set by resolve_vllm_python)
HARNESS_PY=""      # interpreter that runs the scoring harness (set by resolve_harness_python)
HARNESS_REUSE="no" # yes if we reused an env that already has torch

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/bootstrap-$(date +%Y-%m-%dT%H%M%S).log"

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "${LOG_FILE}"; }
warn() { printf '[%s] WARN  %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "${LOG_FILE}" >&2; }
die()  { printf '[%s] ERROR %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "${LOG_FILE}" >&2; exit 1; }

usage() {
  cat <<'EOF'
Usage: ./quality_bootstrap.sh [--stage check|prep|run|all|serve|full] [options]

Stages:
  check   Probe inference and judge endpoints, report served models. No changes.
  prep    venv + deps + model warm-up + health gates. Hands-free, no eval.
  run     Run the eval non-interactively.
  all     prep then run (default).
  serve   Start the vLLM server(s) locally, then auto-configure config.yaml.
  full    serve + prep + run + publish in one command (the whole quality part).

Options:
  --stage <name>      check | prep | run | all | serve   (default: all)
  --auto              Detect live vLLM servers and write their host/ports into config.yaml
  --write-config      Write a Cogniware-owned evalq-config.yaml next to this script, then exit
  --publish s3        Upload results to S3 after a run (default: off)
  --dataset <path>    Dataset path relative to app/   (default: datasets/alpaca_squad_format.json)
  --nprompts <n>      Number of prompts to evaluate   (default: 5)
  --repo <url>        Git URL to clone if the repo is not already here
  --host <ip>         Point config.yaml endpoints at this host (e.g. the test box IP)
  --update            git pull an existing checkout before running
  --yes               Confirm __METADATA__.json is current (skip the metadata gate)
  -h, --help          Show this help

The repo is auto-provisioned: if app/ is not next to this script, it is cloned
from --repo into ./bmtest-scripts. Drop just this script on a fresh box and run.

With --auto, the script scans local ports for running OpenAI-compatible servers,
matches the one serving the judge model vs the model under test, and rewrites the
config endpoints to match. No need to remember which port is which.

Common env overrides:
  EVALQ_REPO_URL, EVALQ_WORKDIR, EVALQ_HOST, EVALQ_INFER_PORT, EVALQ_JUDGE_PORT,
  EVALQ_JUDGE_MODEL, EVALQ_INFER_MODEL, EVALQ_INFER_GPU, EVALQ_JUDGE_GPU,
  EVALQ_GPU_MEM, EVALQ_MAX_MODEL_LEN, EVALQ_AUTO_HOST, EVALQ_DATASET,
  EVALQ_NPROMPTS, EVALQ_PREFIX, METADATA_CONFIRMED=yes

HF_TOKEN is optional to export: if it is not set, serve reads a saved token
from ~/.cache/huggingface/token, and if there is none it prompts once and saves
it there for future runs. GPU memory per model is sized automatically from free
memory and the GPU count; override with EVALQ_GPU_MEM. Each model's context is
capped by EVALQ_MAX_MODEL_LEN (default 8192) so two models share one card safely.

Integration (running after a performance stage that already set up vLLM):
  EVALQ_VLLM_PYTHON        Path to a python that already has vLLM. If set and
                           working, we reuse it instead of installing our own.
                           This is the portability lever: inherit the working
                           environment rather than pinning versions per machine.
  EVALQ_VLLM_VERSION       Pinned vLLM version for the bare-machine fallback.
  EVALQ_TRANSFORMERS_VERSION  Pinned transformers for the fallback.
  EVALQ_REAP_ORPHANS=yes   Allow killing stray vLLM workers on low GPU memory.
                           Off by default so we never kill a perf server on purpose.
EOF
}

# ---------------------------------------------------------------------------
# Flag parsing
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)    STAGE="${2:?--stage needs a value}"; shift 2;;
    --publish)  PUBLISH="${2:?--publish needs a value}"; shift 2;;
    --dataset)  DATASET="${2:?--dataset needs a value}"; shift 2;;
    --nprompts) NPROMPTS="${2:?--nprompts needs a value}"; shift 2;;
    --repo)     REPO_URL="${2:?--repo needs a value}"; shift 2;;
    --host)     HOST_OVERRIDE="${2:?--host needs a value}"; shift 2;;
    --auto)     AUTO_DETECT="yes"; shift;;
    --write-config) WRITE_CONFIG="yes"; shift;;
    --update)   UPDATE_REPO="yes"; shift;;
    --yes)      METADATA_CONFIRMED="yes"; shift;;
    -h|--help)  usage; exit 0;;
    *)          die "Unknown argument: $1 (try --help)";;
  esac
done

# ---------------------------------------------------------------------------
# Config ownership. We do not depend on the upstream repo's private config.
# OWN_CONFIG lives next to this script; if present it is stamped over the
# repo's app/config.yaml on every run. --write-config generates a default.
# ---------------------------------------------------------------------------
OWN_CONFIG="${SCRIPT_DIR}/evalq-config.yaml"

write_default_config() {
  cat > "${OWN_CONFIG}" <<'YAML'
# Cogniware GenAI EvalQ - quality harness configuration (Cogniware-owned).
# This file is the source of truth. It is stamped over the repo's config on
# every run, so upstream changes to the private repo cannot affect our runs.

task: qa                       # qa | summarization | code
concurrency: [4,8,16,32,64,128,256,512,1024]
datasetFileName: "datasets/alpaca_squad_format.json"

datasetConfig:
  name: squad
  sampleSize: 10
  split: validation

# The model under test is Llama-3-8B (GPU 0). The judge is Mistral-7B (GPU 1).
# Both run on the one instance. Keeping the judge a different model preserves
# independent grading.
inference_model:
  endpoint_type: openai_compatible
  base_url: http://127.0.0.1:6080
  api_key: "EMPTY"
  model_name: meta-llama/Meta-Llama-3-8B-Instruct

judge_model:
  judge_model_url: http://127.0.0.1:5080/v1/chat/completions
  name: mistralai/Mistral-7B-Instruct-v0.2

output_dir: outputs/
YAML
  log "Wrote Cogniware config to ${OWN_CONFIG}"
}

stamp_config() {
  # Copy our owned config over the repo's, if we have one.
  if [[ -f "${OWN_CONFIG}" ]]; then
    cp "${OWN_CONFIG}" "${CONFIG_FILE}"
    log "Stamped Cogniware config into ${CONFIG_FILE}"
  else
    warn "No ${OWN_CONFIG} found; using the repo's config.yaml as-is. Run --write-config to own it."
  fi
}

# ---------------------------------------------------------------------------
# Repo provisioning: make sure the harness code is present, then point all
# repo-relative paths at it. If app/ is already next to this script, use it.
# Otherwise clone REPO_URL into ./bmtest-scripts. With --update, pull latest.
# ---------------------------------------------------------------------------
ensure_repo() {
  command -v git >/dev/null 2>&1 || die "git is not installed. Install git or place the repo manually."

  if [[ -f "${SCRIPT_DIR}/app/cw-qualitymain.py" ]]; then
    REPO_ROOT="${SCRIPT_DIR}"
    log "Using repo already present at ${REPO_ROOT}"
  else
    local checkout="${WORKDIR}/bmtest-scripts"
    if [[ -f "${checkout}/app/cw-qualitymain.py" ]]; then
      REPO_ROOT="${checkout}"
      log "Using existing checkout at ${REPO_ROOT}"
    else
      log "Cloning ${REPO_URL} into ${checkout}"
      git clone "${REPO_URL}" "${checkout}" \
        || die "Clone failed. If the repo is private, set up a token or SSH key, or place app/ manually."
      REPO_ROOT="${checkout}"
    fi
  fi

  APP_DIR="${REPO_ROOT}/app"
  CONFIG_FILE="${APP_DIR}/config.yaml"
  [[ -f "${APP_DIR}/cw-qualitymain.py" ]] || die "Harness entrypoint missing under ${APP_DIR}"

  if [[ "${UPDATE_REPO}" == "yes" ]]; then
    log "Updating checkout (git pull)"
    ( cd "${REPO_ROOT}" && git pull --ff-only ) \
      || warn "git pull failed (local changes?). Continuing with the current checkout."
  fi

  # Our config wins over the repo's private one.
  stamp_config

  if [[ -n "${HOST_OVERRIDE}" ]]; then
    [[ -f "${CONFIG_FILE}" ]] || die "Cannot set host: ${CONFIG_FILE} not found"
    log "Pointing config.yaml endpoints at host ${HOST_OVERRIDE}"
    # Rewrite host in the uncommented base_url and judge_model_url lines only.
    sed -i -E "s#(^[[:space:]]*base_url:[[:space:]]*https?://)[^:/]+#\1${HOST_OVERRIDE}#; \
               s#(^[[:space:]]*judge_model_url:[[:space:]]*https?://)[^:/]+#\1${HOST_OVERRIDE}#" \
      "${CONFIG_FILE}"
  fi
}

# ---------------------------------------------------------------------------
# Config resolution: pull the real endpoints out of app/config.yaml so the
# health gate checks exactly what the harness will hit.
# ---------------------------------------------------------------------------
resolve_endpoints() {
  [[ -f "${CONFIG_FILE}" ]] || die "Config not found: ${CONFIG_FILE}"

  # First uncommented base_url line.
  local infer_url judge_url
  infer_url="$(grep -E '^[[:space:]]*base_url:' "${CONFIG_FILE}" \
                | grep -v '^[[:space:]]*#' | head -1 \
                | sed -E 's/.*base_url:[[:space:]]*//; s/[[:space:]]*#.*//; s/[[:space:]]*$//')"

  judge_url="$(grep -E '^[[:space:]]*judge_model_url:' "${CONFIG_FILE}" \
                | grep -v '^[[:space:]]*#' | head -1 \
                | sed -E 's/.*judge_model_url:[[:space:]]*//; s/[[:space:]]*#.*//; s/[[:space:]]*$//')"

  # Fall back to host:port defaults if config did not yield a URL.
  if [[ -z "${infer_url}" ]]; then
    infer_url="http://${FALLBACK_HOST}:${FALLBACK_INFER_PORT}"
    warn "No base_url in config; falling back to ${infer_url}"
  fi
  if [[ -z "${judge_url}" ]]; then
    judge_url="http://${FALLBACK_HOST}:${FALLBACK_JUDGE_PORT}/v1/chat/completions"
    warn "No judge_model_url in config; falling back to ${judge_url}"
  fi

  # Normalise to base URLs (strip trailing path so we can hit /health and /v1/models).
  INFER_BASE="${infer_url%/}"
  INFER_BASE="${INFER_BASE%/v1/chat/completions}"
  JUDGE_BASE="${judge_url%/}"
  JUDGE_BASE="${JUDGE_BASE%/v1/chat/completions}"

  log "Inference endpoint: ${INFER_BASE}"
  log "Judge endpoint:     ${JUDGE_BASE}"
}

# ---------------------------------------------------------------------------
# Config setters (sed on the uncommented lines only)
# ---------------------------------------------------------------------------
set_cfg_base()  { sed -i -E "s#(^[[:space:]]*base_url:[[:space:]]*).*#\1http://$1:$2#" "${CONFIG_FILE}"; }
set_cfg_judge() { sed -i -E "s#(^[[:space:]]*judge_model_url:[[:space:]]*).*#\1http://$1:$2/v1/chat/completions#" "${CONFIG_FILE}"; }
set_cfg_model() { sed -i -E "s#(^[[:space:]]*model_name:[[:space:]]*).*#\1$1#" "${CONFIG_FILE}"; }

# ---------------------------------------------------------------------------
# Detect live OpenAI-compatible servers on a host.
# Prints one "port model_id" line per server found.
# ---------------------------------------------------------------------------
detect_servers() {
  local host="$1" cand p models id
  cand="$( { ss -ltn 2>/dev/null | awk 'NR>1{print $4}' | sed -E 's/.*:([0-9]+)$/\1/'; \
            printf '6080\n5080\n8000\n9000\n8080\n'; } | grep -E '^[0-9]+$' | sort -un )"
  for p in ${cand}; do
    models="$(curl -fsS --max-time 2 "http://${host}:${p}/v1/models" 2>/dev/null || true)"
    [[ -z "${models}" ]] && continue
    id="$(printf '%s' "${models}" | grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' | head -1 \
          | sed -E 's/.*"id"[[:space:]]*:[[:space:]]*"([^"]*)".*/\1/')"
    [[ -n "${id}" ]] && printf '%s %s\n' "${p}" "${id}"
  done
}

# ---------------------------------------------------------------------------
# Auto-configure: find the live servers, decide which is judge vs inference
# by the served model, and write host + ports (+ inference model) into config.
# ---------------------------------------------------------------------------
autoconfig() {
  [[ -f "${CONFIG_FILE}" ]] || die "Cannot auto-configure: ${CONFIG_FILE} not found"
  local host="${AUTO_HOST}"
  log "Auto-detecting vLLM servers on ${host}"

  # Configured model names: inference model_name and the judge 'name:'.
  local judge_name infer_name
  judge_name="$(grep -E '^[[:space:]]*name:' "${CONFIG_FILE}" \
                 | sed -E 's/.*name:[[:space:]]*//; s/[[:space:]]*$//' | grep '/' | head -1)"
  infer_name="$(grep -E '^[[:space:]]*model_name:' "${CONFIG_FILE}" \
                 | grep -v '^[[:space:]]*#' \
                 | sed -E 's/.*model_name:[[:space:]]*//; s/[[:space:]]*$//' | head -1)"

  local infer_port="" judge_port="" infer_model="" first_port="" first_id="" port id
  while read -r port id; do
    [[ -z "${port}" ]] && continue
    log "  found :${port} serving ${id}"
    [[ -z "${first_port}" ]] && { first_port="${port}"; first_id="${id}"; }
    if [[ -n "${judge_name}" && "${id}" == "${judge_name}" ]]; then
      judge_port="${port}"
    fi
    if [[ -n "${infer_name}" && "${id}" == "${infer_name}" ]]; then
      infer_port="${port}"; infer_model="${id}"
    fi
  done < <(detect_servers "${host}")

  [[ -n "${first_port}" ]] \
    || die "No live OpenAI servers found on ${host}. Start it first, or run --stage serve."

  # Single-model mode: judge and inference are the same model, so one server
  # handles both. Point both endpoints at whichever server serves that model.
  if [[ -n "${infer_name}" && "${infer_name}" == "${judge_name}" ]]; then
    local p="${infer_port:-${judge_port:-$first_port}}"
    set_cfg_base  "${host}" "${p}"
    set_cfg_judge "${host}" "${p}"
    set_cfg_model "${first_id}"
    log "  single model (${first_id}) -> both roles on http://${host}:${p}"
    return 0
  fi

  # Two-model mode.
  if [[ -n "${infer_port}" ]]; then
    set_cfg_base "${host}" "${infer_port}"
    [[ -n "${infer_model}" ]] && set_cfg_model "${infer_model}"
    log "  inference -> http://${host}:${infer_port} (${infer_model})"
  else
    warn "  no inference server identified; left base_url unchanged"
  fi
  if [[ -n "${judge_port}" ]]; then
    set_cfg_judge "${host}" "${judge_port}"
    log "  judge -> http://${host}:${judge_port}"
  else
    warn "  no judge server identified; left judge_model_url unchanged"
  fi
}

# ---------------------------------------------------------------------------
# serve stage: start the two vLLM servers, wait for health, then autoconfig.
# Requires a GPU box and HF_TOKEN for the gated models.
# ---------------------------------------------------------------------------
launch_vllm() {
  local label="$1" model="$2" port="$3" gpu="$4" mem="$5" sdir="$6"
  if curl -fsS --max-time 2 "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
    log "  ${label} already up on :${port}, skipping launch"; return 0
  fi
  log "  launching ${label}: ${model} on GPU ${gpu}, port ${port} (mem ${mem}, max-len ${MAX_MODEL_LEN})"
  CUDA_VISIBLE_DEVICES="${gpu}" setsid nohup \
    "${VLLM_PY}" -m vllm.entrypoints.openai.api_server \
      --model "${model}" --port "${port}" --gpu-memory-utilization "${mem}" \
      --max-model-len "${MAX_MODEL_LEN}" \
      >"${sdir}/${label}.log" 2>&1 &
  echo $! > "${sdir}/${label}.pid"
}

wait_health() {
  local base="$1" label="$2" i
  log "  waiting for ${label} at ${base} (model load can take a few minutes)"
  for ((i = 1; i <= 60; i++)); do
    curl -fsS --max-time 3 "${base}/health" >/dev/null 2>&1 && { log "  ${label} healthy"; return 0; }
    sleep 5
  done
  die "${label} did not become healthy. See the serve log for ${label}."
}

# Resolve a Python interpreter that can run vLLM. Portability rule: REUSE an
# existing working vLLM (e.g. the one the performance stage already installed
# on this machine) instead of installing our own. Only install the pinned
# pair as a last resort on a bare machine. Sets the global VLLM_PY.
resolve_vllm_python() {
  # 1. Explicit override: point at a known-good interpreter/venv.
  if [[ -n "${EVALQ_VLLM_PYTHON:-}" ]] && "${EVALQ_VLLM_PYTHON}" -c "import vllm" 2>/dev/null; then
    VLLM_PY="${EVALQ_VLLM_PYTHON}"; log "vLLM: using EVALQ_VLLM_PYTHON (${VLLM_PY})"; return 0
  fi
  # 2. Our own managed venv from a previous run.
  if [[ -x "${VLLM_VENV}/bin/python" ]] && "${VLLM_VENV}/bin/python" -c "import vllm" 2>/dev/null; then
    VLLM_PY="${VLLM_VENV}/bin/python"; log "vLLM: reusing venv ${VLLM_VENV}"; return 0
  fi
  # 3. Whatever vLLM the surrounding environment already provides
  #    (this is the integration path: the performance stage set it up).
  if command -v python3 >/dev/null 2>&1 && python3 -c "import vllm" 2>/dev/null; then
    VLLM_PY="$(command -v python3)"; log "vLLM: reusing the vLLM already present in the active environment"; return 0
  fi
  # 4. Bare machine: install vLLM. Default to the current release so this runs
  #    on whatever driver the box has; pin only if EVALQ_VLLM_VERSION is set.
  python3 -m venv "${VLLM_VENV}"
  "${VLLM_VENV}/bin/pip" install --quiet --upgrade pip
  if [[ -n "${VLLM_VERSION}" ]]; then
    warn "No existing vLLM found. Installing pinned vllm==${VLLM_VERSION}${TRANSFORMERS_VERSION:+, transformers==${TRANSFORMERS_VERSION}}."
    if [[ -n "${TRANSFORMERS_VERSION}" ]]; then
      "${VLLM_VENV}/bin/pip" install --quiet "vllm==${VLLM_VERSION}" "transformers==${TRANSFORMERS_VERSION}"
    else
      "${VLLM_VENV}/bin/pip" install --quiet "vllm==${VLLM_VERSION}"
    fi
  else
    warn "No existing vLLM found. Installing the current vllm release (it pulls a matching torch/transformers)."
    warn "If this box has an old driver and the latest wheel fails, set EVALQ_VLLM_VERSION to a known-good pin (e.g. 0.10.1.1) and re-run."
    "${VLLM_VENV}/bin/pip" install --quiet vllm
  fi
  VLLM_PY="${VLLM_VENV}/bin/python"
}

# Detect GPU count AND free memory, then place the servers and size each
# model's memory slice from what is actually available. Only overrides values
# the user did not set explicitly.
#   single model  -> one server on GPU 0, most of the free card
#   >= 2 GPUs     -> inference GPU 0, judge GPU 1, dedicated
#   1 GPU         -> both share GPU 0, free memory split between them
plan_gpu_layout() {
  local n
  n="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
  if [[ -z "${n}" || "${n}" -lt 1 ]]; then
    warn "Could not detect GPU count; using the configured GPU layout."
    return 0
  fi

  # Total and free MiB on GPU 0 (the shared card in the single-GPU case).
  local total free
  total="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)"
  free="$(nvidia-smi --query-gpu=memory.free  --format=csv,noheader,nounits 2>/dev/null | head -1)"
  log "Detected ${n} GPU(s). GPU 0: ${free} MiB free of ${total} MiB."

  # models sharing GPU 0
  local per_card=1
  if [[ "${JUDGE_MODEL}" == "${SERVE_INFER_MODEL}" ]]; then
    [[ -z "${INFER_GPU_SET}" ]] && INFER_GPU=0
    per_card=1
  elif [[ "${n}" -ge 2 ]]; then
    [[ -z "${INFER_GPU_SET}" ]] && INFER_GPU=0
    [[ -z "${JUDGE_GPU_SET}" ]] && JUDGE_GPU=1
    per_card=1
  else
    [[ -z "${INFER_GPU_SET}" ]] && INFER_GPU=0
    [[ -z "${JUDGE_GPU_SET}" ]] && JUDGE_GPU=0
    per_card=2
  fi

  # Size each model's slice from free memory, keeping ~8% headroom, then
  # divide across the models that will share the card. gpu-memory-utilization
  # is a fraction of TOTAL, so we compute (free * 0.92 / per_card) / total.
  if [[ -z "${GPU_MEM_SET}" && -n "${total}" && -n "${free}" && "${total}" -gt 0 ]]; then
    local util
    util="$(awk -v f="${free}" -v t="${total}" -v c="${per_card}" \
      'BEGIN { u = (f * 0.92 / c) / t; if (u > 0.90) u = 0.90; if (u < 0.20) u = 0.20; printf "%.2f", u }')"
    GPU_MEM_FRACTION="${util}"
  fi

  if [[ "${per_card}" -eq 2 ]]; then
    log "Layout: single GPU. Both models on GPU 0 at mem ${GPU_MEM_FRACTION} each (from free memory), max-len ${MAX_MODEL_LEN}."
  elif [[ "${JUDGE_MODEL}" == "${SERVE_INFER_MODEL}" ]]; then
    log "Layout: one model, both roles on GPU ${INFER_GPU} at mem ${GPU_MEM_FRACTION}."
  else
    log "Layout: inference GPU ${INFER_GPU}, judge GPU ${JUDGE_GPU}, mem ${GPU_MEM_FRACTION} each (dedicated)."
  fi
}

# Make sure we have a Hugging Face token, so the user does not have to export
# it every run. Order: env -> saved token file -> interactive prompt (and we
# save it for next time). Falls through with a warning if none and no terminal.
ensure_hf_token() {
  [[ -n "${HF_TOKEN:-}" ]] && return 0
  if [[ -n "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then export HF_TOKEN="${HUGGING_FACE_HUB_TOKEN}"; return 0; fi

  local tf="${HOME}/.cache/huggingface/token"
  if [[ -s "${tf}" ]]; then
    export HF_TOKEN="$(tr -d '\r\n' < "${tf}")"
    log "Using the saved Hugging Face token (${tf})."
    return 0
  fi

  if [[ -t 0 ]]; then
    local tok
    read -rs -p "    Enter your Hugging Face token (hidden, saved for next time): " tok; echo
    if [[ -n "${tok}" ]]; then
      export HF_TOKEN="${tok}"
      mkdir -p "$(dirname "${tf}")"
      printf '%s' "${tok}" > "${tf}"; chmod 600 "${tf}"
      log "Token saved to ${tf}. Future runs will not prompt."
      return 0
    fi
  fi
  warn "No Hugging Face token found. Gated model downloads will fail. Set HF_TOKEN or run 'hf auth login'."
}

stage_serve() {
  local sdir="${WORKDIR}/serve-logs"; mkdir -p "${sdir}"
  ensure_hf_token

  # Log the driver's CUDA version so a mismatch is visible up front.
  if command -v nvidia-smi >/dev/null 2>&1; then
    log "Driver reports: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1) (CUDA $(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9.]*\).*/\1/p' | head -1))"
  fi

  resolve_vllm_python
  plan_gpu_layout

  # Free-memory preflight. In an integrated flow the performance stage may
  # still hold a GPU on purpose, so we do NOT kill anything by default; we
  # only warn. Set EVALQ_REAP_ORPHANS=yes to auto-kill stray vLLM workers.
  if command -v nvidia-smi >/dev/null 2>&1; then
    local freemb
    freemb="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | sort -n | head -1)"
    if [[ -n "${freemb}" && "${freemb}" -lt 20000 ]]; then
      if [[ "${EVALQ_REAP_ORPHANS:-no}" == "yes" ]]; then
        warn "A GPU shows only ${freemb} MiB free. EVALQ_REAP_ORPHANS=yes, killing stray vLLM workers."
        pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
        sleep 3
      else
        warn "A GPU shows only ${freemb} MiB free. If that is a stale worker, clear it (pkill -9 -f vllm) or set EVALQ_REAP_ORPHANS=yes."
      fi
    fi
  fi

  local single="no"
  [[ "${JUDGE_MODEL}" == "${SERVE_INFER_MODEL}" ]] && single="yes"

  launch_vllm "inference" "${SERVE_INFER_MODEL}" "${SERVE_INFER_PORT}" "${INFER_GPU}" "${GPU_MEM_FRACTION}" "${sdir}"
  if [[ "${single}" == "yes" ]]; then
    log "  judge uses the same model as inference; one server serves both roles (no second launch)."
  else
    launch_vllm "judge" "${JUDGE_MODEL}" "${SERVE_JUDGE_PORT}" "${JUDGE_GPU}" "${GPU_MEM_FRACTION}" "${sdir}"
  fi

  wait_health "http://127.0.0.1:${SERVE_INFER_PORT}" "inference"
  [[ "${single}" == "yes" ]] || wait_health "http://127.0.0.1:${SERVE_JUDGE_PORT}" "judge"

  AUTO_HOST="127.0.0.1"
  autoconfig
  if [[ "${single}" == "yes" ]]; then
    log "serve complete. ${SERVE_INFER_MODEL} on GPU ${INFER_GPU}, port ${SERVE_INFER_PORT}, serving both roles."
  else
    log "serve complete. inference :${SERVE_INFER_PORT} (GPU ${INFER_GPU}), judge :${SERVE_JUDGE_PORT} (GPU ${JUDGE_GPU})."
  fi
  log "Logs under ${sdir}."
}

# ---------------------------------------------------------------------------
# Endpoint probe (used by `check` and by the health gate)
#   $1 = label, $2 = base url
# ---------------------------------------------------------------------------
probe_endpoint() {
  local label="$1" base="$2"
  log "Probing ${label} at ${base} ..."

  if curl -fsS --max-time 5 "${base}/health" >/dev/null 2>&1; then
    log "  ${label} /health           OK"
  else
    warn "  ${label} /health           no response"
    return 1
  fi

  local models served
  models="$(curl -fsS --max-time 5 "${base}/v1/models" 2>/dev/null || true)"
  served="$(printf '%s' "${models}" | grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' | head -1 \
            | sed -E 's/.*"id"[[:space:]]*:[[:space:]]*"([^"]*)".*/\1/')"
  if [[ -n "${served}" ]]; then
    log "  ${label} serving model:     ${served}"
  else
    warn "  ${label} /v1/models returned no model id"
  fi
  return 0
}

# ---------------------------------------------------------------------------
# Stage: check
# ---------------------------------------------------------------------------
stage_check() {
  resolve_endpoints
  local ok=0
  probe_endpoint "INFERENCE" "${INFER_BASE}" || ok=1
  probe_endpoint "JUDGE"     "${JUDGE_BASE}" || ok=1
  if [[ ${ok} -eq 0 ]]; then
    log "Both endpoints responded."
  else
    warn "One or more endpoints did not respond. Check the vLLM servers and ports."
  fi
  return ${ok}
}

# ---------------------------------------------------------------------------
# Stage: prep  (env -> deps -> warm-up -> health gate)
# ---------------------------------------------------------------------------
# Choose the interpreter that runs the scoring harness. To avoid a multi-GB
# torch reinstall (and the disk / version issues that come with it), REUSE an
# environment that already has torch: EVALQ_VLLM_PYTHON, then our vLLM venv.
# Only fall back to a dedicated harness venv if neither has torch.
resolve_harness_python() {
  [[ -n "${HARNESS_PY}" ]] && return 0
  local py
  for py in "${EVALQ_VLLM_PYTHON:-}" "${VLLM_VENV}/bin/python"; do
    [[ -n "${py}" && -x "${py}" ]] || continue
    if "${py}" -c "import torch" 2>/dev/null; then
      HARNESS_PY="${py}"; HARNESS_REUSE="yes"
      log "Harness: reusing ${py} (torch already present, no reinstall)."
      return 0
    fi
  done
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    log "Harness: creating venv at ${VENV_DIR}"
    python3 -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/python" -m pip install --quiet --upgrade pip
  fi
  HARNESS_PY="${VENV_DIR}/bin/python"; HARNESS_REUSE="no"
}

# Install only the harness libraries that are actually missing from the chosen
# interpreter. Skips torch/vllm entirely when reusing an env that has them.
ensure_harness_deps() {
  resolve_harness_python

  # import name -> pip name
  local mods=(evaluate:evaluate bert_score:bert-score rouge_score:rouge-score \
              sacrebleu:sacrebleu sentence_transformers:sentence-transformers \
              reportlab:reportlab seaborn:seaborn matplotlib:matplotlib \
              pandas:pandas numpy:numpy yaml:pyyaml requests:requests \
              sklearn:scikit-learn)
  local need=() m impname pipname
  for m in "${mods[@]}"; do
    impname="${m%%:*}"; pipname="${m##*:}"
    "${HARNESS_PY}" -c "import ${impname}" 2>/dev/null || need+=("${pipname}")
  done
  # A fresh (non-reused) venv also needs torch for bert-score.
  if [[ "${HARNESS_REUSE}" == "no" ]] && ! "${HARNESS_PY}" -c "import torch" 2>/dev/null; then
    need+=("torch")
  fi

  if [[ "${#need[@]}" -eq 0 ]]; then
    log "Harness libraries already present; nothing to install."
  else
    log "Installing missing harness libraries: ${need[*]}"
    "${HARNESS_PY}" -m pip install --quiet "${need[@]}"
  fi

  "${HARNESS_PY}" - <<'PY'
import importlib.util as u
mods = ["evaluate","bert_score","rouge_score","sacrebleu",
        "sentence_transformers","pandas","numpy","yaml","requests","reportlab","sklearn"]
missing = [m for m in mods if u.find_spec(m) is None]
import sys
if missing:
    print("Still missing: " + ", ".join(missing)); sys.exit(1)
print("All harness libraries import cleanly.")
PY
}

warm_models() {
  log "Warming model cache (BERTScore + sentence-transformers)"
  "${HARNESS_PY}" - <<'PY' || true
# Best-effort. If the box is offline, the run can still proceed if the cache
# is already populated; this just avoids a cold-start stall mid-run.
try:
    from sentence_transformers import SentenceTransformer
    SentenceTransformer("all-MiniLM-L6-v2")
    print("  sentence-transformers cached")
except Exception as e:
    print(f"  sentence-transformers warm-up skipped: {e}")
try:
    import bert_score
    bert_score.score(["warmup"], ["warmup"], lang="en", verbose=False)
    print("  bert-score cached")
except Exception as e:
    print(f"  bert-score warm-up skipped: {e}")
PY
}

judge_canary() {
  log "Judge canary: one scoring call, checking the response parses"
  local resp content
  resp="$(curl -fsS --max-time 30 "${JUDGE_BASE}/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            -d "{\"model\":\"${JUDGE_MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Return JSON only: {\\\"ok\\\": 5}\"}],\"temperature\":0}" \
            2>/dev/null || true)"
  content="$(printf '%s' "${resp}" | grep -o '"content"[[:space:]]*:[[:space:]]*"[^"]*"' | head -1 || true)"
  if [[ -z "${content}" ]]; then
    warn "Judge canary returned no content. Endpoint is up but not answering chat completions as expected."
    return 1
  fi
  if printf '%s' "${content}" | grep -q '{'; then
    log "  Judge canary returned JSON-looking content. OK."
  else
    warn "  Judge canary returned content but no JSON object. Watch for judge_parse_error in results."
  fi
  return 0
}

health_gate() {
  log "Health gate: waiting up to $((HEALTH_RETRIES * HEALTH_INTERVAL))s for endpoints"
  local i
  for ((i = 1; i <= HEALTH_RETRIES; i++)); do
    if probe_endpoint "INFERENCE" "${INFER_BASE}" >/dev/null 2>&1 \
       && probe_endpoint "JUDGE" "${JUDGE_BASE}" >/dev/null 2>&1; then
      log "Both endpoints healthy on attempt ${i}"
      probe_endpoint "INFERENCE" "${INFER_BASE}"
      probe_endpoint "JUDGE"     "${JUDGE_BASE}"
      judge_canary || warn "Proceeding despite judge canary warning."
      return 0
    fi
    sleep "${HEALTH_INTERVAL}"
  done
  die "Health gate failed: endpoints did not come up. Nothing was run."
}

stage_prep() {
  resolve_endpoints
  ensure_harness_deps
  warm_models
  health_gate
  log "Prep complete. Environment ready and endpoints verified."
}

# ---------------------------------------------------------------------------
# Populate app/__METADATA__.json from what actually ran. The harness only
# refreshes run_id and timestamp and carries every other field forward verbatim,
# so without this the results inherit whatever label was in the file. We detect
# the model under test, judge, GPU hardware, vLLM version, CUDA and dataset, and
# let env vars override the descriptive fields.
# ---------------------------------------------------------------------------
write_run_metadata() {
  local mf="${APP_DIR}/__METADATA__.json"
  [[ -f "${mf}" ]] || { warn "No __METADATA__.json found to update; skipping."; return 0; }

  # vLLM version: first interpreter that can import vllm.
  local vpy vver=""
  for vpy in "${EVALQ_VLLM_PYTHON:-}" "${VLLM_VENV}/bin/python" "$(command -v python3 || true)"; do
    [[ -n "${vpy}" && -x "${vpy}" ]] || continue
    vver="$("${vpy}" -c "import vllm,sys; sys.stdout.write(vllm.__version__)" 2>/dev/null || true)"
    [[ -n "${vver}" ]] && break
  done

  # Hardware: count and type of GPUs, e.g. "1xH100".
  local hw="${EVALQ_HW:-}" cuda=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    cuda="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9.]*\).*/\1/p' | head -1)"
    if [[ -z "${hw}" ]]; then
      local names count type
      names="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
      count="$(printf '%s\n' "${names}" | grep -c .)"
      case "${names}" in
        *H200*) type="H200";; *H100*) type="H100";; *A100*) type="A100";;
        *L40*) type="L40S";; *) type="GPU";;
      esac
      [[ -n "${count}" && "${count}" -ge 1 ]] && hw="${count}x${type}"
    fi
  fi

  # Model under test from the stamped config.
  local model
  model="$(grep -E '^[[:space:]]*model_name:' "${CONFIG_FILE}" 2>/dev/null \
            | grep -v '^[[:space:]]*#' \
            | sed -E 's/.*model_name:[[:space:]]*//; s/^["'\'']//; s/["'\'']?[[:space:]]*$//' \
            | head -1)"
  local dataset; dataset="$(basename "${DATASET}")"

  # Use case: explicit override wins, else derive from the config task field.
  local usecase="${EVALQ_USECASE:-}"
  if [[ -z "${usecase}" ]]; then
    local task
    task="$(grep -E '^[[:space:]]*task:' "${CONFIG_FILE}" 2>/dev/null \
             | grep -v '^[[:space:]]*#' | sed -E 's/.*task:[[:space:]]*//; s/[[:space:]]*#.*$//; s/[[:space:]]*$//' | head -1)"
    case "${task}" in
      qa|QA) usecase="QA";;
      summarization) usecase="Summarization";;
      code) usecase="Code";;
      "" ) usecase="";;
      * ) usecase="${task}";;
    esac
  fi

  MF="${mf}" M_MODEL="${model}" M_JUDGE="${JUDGE_MODEL}" M_HW="${hw}" M_VLLM="${vver}" \
  M_CUDA="${cuda}" M_DATASET="${dataset}" M_MAXLEN="${MAX_MODEL_LEN}" M_MEM="${GPU_MEM_FRACTION}" \
  M_NPROMPTS="${NPROMPTS}" M_USECASE="${usecase}" M_NOTES="${EVALQ_NOTES:-}" \
  M_PRODUCT="${EVALQ_PRODUCT_NAME:-}" M_LABEL="${EVALQ_TEST_LABEL:-}" \
  "${HARNESS_PY:-python3}" - <<'PY'
import json, os
mf = os.environ["MF"]
try:
    with open(mf) as f: m = json.load(f)
except Exception:
    m = {}
def setif(k, v):
    if v: m[k] = v
setif("modelName", os.environ.get("M_MODEL"))
setif("datasetName", os.environ.get("M_DATASET"))
setif("hardwarePlatform", os.environ.get("M_HW"))
if os.environ.get("M_VLLM"): m["productVersion"] = "vLLM " + os.environ["M_VLLM"]
setif("useCase", os.environ.get("M_USECASE"))
setif("productName", os.environ.get("M_PRODUCT"))
setif("testRunLabel", os.environ.get("M_LABEL"))
m["isQualityRun"] = True
m["notes"] = os.environ.get("M_NOTES") or (
    "model_under_test={}; judge={}; max-model-len={}; gpu-mem={}; CUDA={}; nPrompts={}".format(
        os.environ.get("M_MODEL",""), os.environ.get("M_JUDGE",""),
        os.environ.get("M_MAXLEN",""), os.environ.get("M_MEM",""),
        os.environ.get("M_CUDA",""), os.environ.get("M_NPROMPTS","")))
with open(mf, "w") as f: json.dump(m, f, indent=2)
print("  metadata: model={} | hw={} | {} | dataset={}".format(
    m.get("modelName","?"), m.get("hardwarePlatform","?"),
    m.get("productVersion","?"), m.get("datasetName","?")))
PY
  log "Stamped __METADATA__.json to match this run."
}

# ---------------------------------------------------------------------------
# Stage: run
# ---------------------------------------------------------------------------
stage_run() {
  [[ -f "${CONFIG_FILE}" ]] || die "Config not found: ${CONFIG_FILE}"

  if [[ "${METADATA_CONFIRMED}" != "yes" ]]; then
    die "Metadata not confirmed. This script now fills __METADATA__.json automatically from the detected model, hardware, vLLM version and dataset; re-run with --yes (or METADATA_CONFIRMED=yes) to proceed. Override any field with EVALQ_HW, EVALQ_USECASE, EVALQ_NOTES, EVALQ_PRODUCT_NAME, EVALQ_TEST_LABEL."
  fi

  # Make sure the harness interpreter and its libraries are ready. This is a
  # no-op when prep already ran; when 'run' is used standalone it resolves the
  # reused env and installs only anything missing (cheap if already present).
  ensure_harness_deps

  # Stamp __METADATA__.json with what actually ran, so the results are labeled
  # correctly instead of carrying whatever was in the file before.
  write_run_metadata

  RUN_ID="${RUN_PREFIX}-$(date +%Y-%m-%dT%H%M)"
  log "Run id: ${RUN_ID}"
  log "Dataset: ${DATASET}   Prompts: ${NPROMPTS}"

  # cw-qualitymain.py reads config.yaml, __METADATA__.json and datasets/ by
  # relative path, so it must run from inside app/.
  ( cd "${APP_DIR}" && "${HARNESS_PY}" cw-qualitymain.py "${RUN_ID}" "${DATASET}" "${NPROMPTS}" )

  local res="${APP_DIR}/outputs/results"
  local rep="${APP_DIR}/outputs/reports"
  for f in "${res}/${RUN_ID}_rundata.csv" "${res}/${RUN_ID}_averaged.csv" \
           "${rep}/${RUN_ID}_report.pdf" "${rep}/${RUN_ID}_hallucination_heatmap.png"; do
    if [[ -f "${f}" ]]; then log "  artifact: ${f}"; else warn "  missing artifact: ${f}"; fi
  done
  log "Run complete."
}

# ---------------------------------------------------------------------------
# Publish (opt-in)
# ---------------------------------------------------------------------------
publish_targets() {
  [[ -z "${PUBLISH}" ]] && return 0
  [[ -n "${RUN_ID}" ]] || die "Cannot publish without a RUN_ID from a run."

  IFS=',' read -ra targets <<< "${PUBLISH}"
  for t in "${targets[@]}"; do
    case "${t}" in
      s3)
        log "Publish: S3"
        resolve_harness_python
        if "${HARNESS_PY}" - <<'PY'
import sys
try:
    import boto3
    boto3.client("sts").get_caller_identity()
except Exception as e:
    print(f"AWS creds check failed: {e}"); sys.exit(1)
PY
        then
          ( cd "${APP_DIR}" && "${HARNESS_PY}" uploadS3.py "${RUN_ID}" )
        else
          warn "Skipping S3 upload: no usable AWS credentials, or boto3 not installed."
        fi
        ;;
      *)
        warn "Unknown publish target: ${t} (only s3 is supported)"
        ;;
    esac
  done
}

# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
log "Stage: ${STAGE}   Log: ${LOG_FILE}"

if [[ "${WRITE_CONFIG}" == "yes" ]]; then
  write_default_config
  log "Edit ${OWN_CONFIG} as needed. It will be stamped into the harness on the next run."
  exit 0
fi

ensure_repo

# --auto: detect live servers and rewrite config before any stage that reads it.
# serve and full run autoconfig themselves after launching, so skip it here.
if [[ "${AUTO_DETECT}" == "yes" && "${STAGE}" != "serve" && "${STAGE}" != "full" ]]; then
  autoconfig
fi

case "${STAGE}" in
  check) stage_check;;
  prep)  stage_prep;;
  serve) stage_serve;;
  run)   stage_run; publish_targets;;
  all)   stage_prep; stage_run; publish_targets;;
  full)  stage_serve; stage_prep; stage_run; publish_targets;;
  *)     die "Unknown stage: ${STAGE} (use check|prep|run|all|serve|full)";;
esac
log "Done."
