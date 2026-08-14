#!/usr/bin/env bash
#
# perf_bootstrap.sh
# Hands-free bootstrap for the AIPerf performance harness -- the performance twin
# of quality-harness/quality_bootstrap.sh.
#
# Same stage shape as the quality harness:
#   check : is aiperf installed and is the target endpoint answering? No changes.
#   setup : venv + client deps (aiperf, pandas). No benchmark, no side effects.
#   run   : the AIPerf warmup + concurrency sweep, then consolidate the report.
#   all   : setup then run.
#   full  : setup, run, and publish to S3.
#
# Publishing (S3) is opt-in via --publish and off by default, so a plain run
# never needs AWS credentials.
#
# The endpoint defaults to the Cogniware gateway on :8000 (auth-gated -- pass
# --api-key or set PERF_API_KEY). Do not target the raw vLLM on :8001 directly.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PERF_VENV_DIR:-$SCRIPT_DIR/venv}"
SWEEP="$SCRIPT_DIR/aiperf-sweep.sh"

# ---------------------------------------------------------------------------
# Defaults (all overridable by env or flags). These export into aiperf-sweep.sh.
# ---------------------------------------------------------------------------
STAGE="all"
PERF_HOST="${PERF_HOST:-localhost}"
PERF_PORT="${PERF_PORT:-8000}"
PERF_API_KEY="${PERF_API_KEY:-}"
PERF_SERVED_NAME="${PERF_SERVED_NAME:-llama-3.3-70b-instruct}"
PERF_MODEL_HF="${PERF_MODEL_HF:-meta-llama/Llama-3.3-70B-Instruct}"
PERF_CONCURRENCIES="${PERF_CONCURRENCIES:-32 64 128 256 512 1024 2048}"
PERF_PHASE_DURATION="${PERF_PHASE_DURATION:-180}"
PERF_WARMUP="${PERF_WARMUP:-1}"
PERF_WARMUP_DURATION="${PERF_WARMUP_DURATION:-180}"
PERF_WARMUP_CONCURRENCY="${PERF_WARMUP_CONCURRENCY:-256}"
PERF_PUBLISH="${PERF_PUBLISH:-none}"
FORCE_VENV="${PERF_FORCE_VENV:-0}"
ASSUME_YES="no"

log()  { echo -e "[perf] $*"; }
die()  { echo -e "[perf][ERROR] $*" >&2; exit 1; }

usage() {
    cat <<'USAGE'
perf_bootstrap.sh -- AIPerf performance harness orchestrator

Usage:
  ./perf_bootstrap.sh --stage <check|setup|run|all|full> [options]

Stages:
  check   Probe aiperf + the target endpoint; report readiness. No changes.
  setup   Create venv and install client deps (aiperf, pandas).
  run     Run the warmup + concurrency sweep and build the report.
  all     setup + run (default).
  full    setup + run + publish to S3.

Common options:
  --stage <name>            Which stage to run (default: all).
  --host <h>                Endpoint host (default: localhost).
  --port <p>                Endpoint port (default: 8000 = Cogniware gateway).
  --url <url>               Full endpoint URL (overrides host/port).
  --api-key <k>             Bearer key for the gateway (or set PERF_API_KEY).
  --served-name <n>         --served-model-name value (default: llama-3.3-70b-instruct).
  --model <hf-id>           HF model id for the tokenizer.
  --concurrencies "a b c"   Space-separated concurrency sweep.
  --duration <sec>          Per-concurrency measured duration (default: 180).
  --warmup-duration <sec>   Warmup duration (default: 180).
  --no-warmup               Skip the warmup leg.
  --smoke                   Fast validation preset: concurrencies "1 2", 20s phases,
                            short warmup. Proves the pipeline end-to-end quickly.
  --publish s3              Upload metadata + averaged CSV to S3 after the run.
  --force-venv              Build/reuse the venv even if aiperf is already on PATH.
  --yes                     Non-interactive (assume yes).
  -h, --help                This help.

Examples:
  ./perf_bootstrap.sh --stage check --api-key "$CW_LOADTEST_API_KEY"
  ./perf_bootstrap.sh --stage all --smoke --api-key "$CW_LOADTEST_API_KEY"
  ./perf_bootstrap.sh --stage full --publish s3 --api-key "$CW_LOADTEST_API_KEY"
USAGE
}

# ---------------------------------------------------------------------------
# Arg parsing
# ---------------------------------------------------------------------------
while [ $# -gt 0 ]; do
    case "$1" in
        --stage)            STAGE="$2"; shift 2 ;;
        --host)             PERF_HOST="$2"; shift 2 ;;
        --port)             PERF_PORT="$2"; shift 2 ;;
        --url)              PERF_URL="$2"; shift 2 ;;
        --api-key)          PERF_API_KEY="$2"; shift 2 ;;
        --served-name)      PERF_SERVED_NAME="$2"; shift 2 ;;
        --model)            PERF_MODEL_HF="$2"; shift 2 ;;
        --concurrencies)    PERF_CONCURRENCIES="$2"; shift 2 ;;
        --duration)         PERF_PHASE_DURATION="$2"; shift 2 ;;
        --warmup-duration)  PERF_WARMUP_DURATION="$2"; shift 2 ;;
        --no-warmup)        PERF_WARMUP="0"; shift ;;
        --smoke)
            PERF_CONCURRENCIES="1 2"
            PERF_PHASE_DURATION="20"
            PERF_WARMUP_DURATION="15"
            PERF_WARMUP_CONCURRENCY="4"
            shift ;;
        --publish)          PERF_PUBLISH="$2"; shift 2 ;;
        --force-venv)       FORCE_VENV="1"; shift ;;
        --yes)              ASSUME_YES="yes"; shift ;;
        -h|--help)          usage; exit 0 ;;
        *) die "Unknown option: $1  (see --help)" ;;
    esac
done

URL="${PERF_URL:-http://${PERF_HOST}:${PERF_PORT}}"

export PERF_HOST PERF_PORT PERF_URL="$URL" PERF_API_KEY PERF_SERVED_NAME PERF_MODEL_HF
export PERF_CONCURRENCIES PERF_PHASE_DURATION PERF_WARMUP PERF_WARMUP_DURATION
export PERF_WARMUP_CONCURRENCY PERF_PUBLISH

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
have_aiperf() { command -v aiperf >/dev/null 2>&1; }
have_pandas() { python3 -c 'import pandas' >/dev/null 2>&1; }

activate_venv_if_present() {
    if [ -f "$VENV_DIR/bin/activate" ]; then
        # shellcheck disable=SC1091
        source "$VENV_DIR/bin/activate"
        return 0
    fi
    return 1
}

endpoint_ready() {
    # returns 0 if /v1/models responds with our served model
    local auth=()
    [ -n "$PERF_API_KEY" ] && auth=(-H "Authorization: Bearer $PERF_API_KEY")
    curl -sf "${auth[@]}" "$URL/v1/models" 2>/dev/null | grep -q "$PERF_SERVED_NAME"
}

# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
stage_setup() {
    log "setup: ensuring aiperf + pandas are available"
    activate_venv_if_present || true

    if [ "$FORCE_VENV" != "1" ] && have_aiperf && have_pandas; then
        log "aiperf found at: $(command -v aiperf)"
        log "pandas present. Skipping venv build (use --force-venv to override)."
        return 0
    fi

    if [ ! -d "$VENV_DIR" ]; then
        log "creating venv at $VENV_DIR"
        python3 -m venv "$VENV_DIR"
    fi
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
    log "installing client deps (aiperf, pandas) ..."
    pip install -q --upgrade pip
    pip install -q -r "$SCRIPT_DIR/requirements.txt"
    # make the venv readable by other users (parity with the original setup)
    chmod -R a+rX "$VENV_DIR" 2>/dev/null || true
    have_aiperf || die "aiperf still not on PATH after install"
    have_pandas || die "pandas still missing after install"
    log "setup complete. aiperf: $(command -v aiperf)"
}

stage_check() {
    log "check: environment + endpoint"
    activate_venv_if_present || true

    if have_aiperf; then log "  aiperf     : OK ($(command -v aiperf))"
    else                 log "  aiperf     : MISSING (run --stage setup)"; fi

    if have_pandas; then log "  pandas     : OK"
    else                 log "  pandas     : MISSING (run --stage setup)"; fi

    log "  endpoint   : $URL  (model: $PERF_SERVED_NAME, auth: $([ -n "$PERF_API_KEY" ] && echo set || echo none))"
    if endpoint_ready; then
        log "  reachable  : OK -- '$PERF_SERVED_NAME' is being served"
    else
        log "  reachable  : NOT READY -- /v1/models did not return '$PERF_SERVED_NAME'"
        log "               (is the gateway up? pass --api-key or set PERF_API_KEY)"
        return 1
    fi
}

stage_run() {
    log "run: AIPerf sweep -> $URL"
    activate_venv_if_present || true
    have_aiperf || die "aiperf not available. Run: ./perf_bootstrap.sh --stage setup"
    have_pandas || die "pandas not available. Run: ./perf_bootstrap.sh --stage setup"
    endpoint_ready || die "endpoint $URL not serving '$PERF_SERVED_NAME'. Fix the endpoint or run --stage check."
    bash "$SWEEP"
}

# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
[ -f "$SWEEP" ] || die "missing $SWEEP"

case "$STAGE" in
    check) stage_check ;;
    setup) stage_setup ;;
    run)   stage_run ;;
    all)   stage_setup; stage_check; stage_run ;;
    full)  PERF_PUBLISH="s3"; export PERF_PUBLISH; stage_setup; stage_check; stage_run ;;
    *) die "Unknown stage: $STAGE  (check|setup|run|all|full)" ;;
esac

log "stage '$STAGE' done."
