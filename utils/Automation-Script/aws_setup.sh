#!/usr/bin/env bash
# aws_setup.sh — standalone AWS/SSM/S3 preparation for Cogniware automation
#
# Purpose:
#   - install and validate the Amazon SSM Agent
#   - register the machine when registration details are available
#   - prepare the host for future S3 uploads and benchmark artifact handling
#   - remain idempotent and safe to run repeatedly
#
# Design notes:
#   - This script intentionally focuses only on AWS/SSM/S3 preparation.
#   - It does not touch CUDA or vLLM logic.
#   - Registration uses environment variables so the script stays portable and
#     does not embed real credentials or fleet identifiers in source control.
#
# Future extension points:
#   - validate_iam_role()
#   - sync_artifacts()

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_DIR="${SCRIPT_DIR}/.cogniware"
CONFIG_FILE="${CONFIG_DIR}/config.env"

FORCE_PROMPT=0
DRY_RUN="${DRY_RUN:-0}"   # honor the value exported by bootstrap.sh
CHECK_ONLY=0

SSM_AGENT_PACKAGE="amazon-ssm-agent"
SSM_AGENT_DEB="/tmp/ssm/ssm-agent.deb"
SSM_AGENT_DIR="/tmp/ssm"
SSM_REGION="${AWS_SSM_REGION:-us-east-1}"
SSM_CODE="${AWS_SSM_CODE:-}"
SSM_ID="${AWS_SSM_ID:-}"

log()   { printf '[INFO] %s\n' "$*"; }
ok()    { printf '[OK] %s\n' "$*"; }
warn()  { printf '[WARN] %s\n' "$*" >&2; }
fail()  { printf '[FAIL] %s\n' "$*" >&2; exit 1; }

have() { command -v "$1" >/dev/null 2>&1; }

usage() {
  cat <<'EOF'
Usage: ./aws_setup.sh [options]

Options:
  --configure-aws       Force the AWS setup wizard to appear again.
  --dry-run             Show planned actions without changing anything.
  --check-only          Validate current AWS/SSM state and exit.
  -h, --help            Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --configure-aws) FORCE_PROMPT=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --check-only) CHECK_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) fail "Unknown argument: $1" ;;
  esac
done

ensure_root_or_sudo() {
  if [[ "$(id -u)" -eq 0 ]]; then
    return 0
  fi
  if ! have sudo; then
    fail "This script needs root privileges or sudo to install and manage SSM components."
  fi
}

run_cmd() {
  if [[ "$(id -u)" -eq 0 ]]; then
    "$@"
  else
    sudo "$@"
  fi
}

load_saved_preference() {
  if [[ -f "$CONFIG_FILE" ]]; then
    # shellcheck disable=SC1091
    source "$CONFIG_FILE"
  fi
  case "${ENABLE_AWS_SETUP:-}" in
    true) return 0 ;;
    false) return 1 ;;
    *) return 2 ;;
  esac
}

save_preference() {
  local enabled="$1"
  mkdir -p "$CONFIG_DIR"
  cat > "$CONFIG_FILE" <<EOF
# Cogniware AWS setup preference
ENABLE_AWS_SETUP=${enabled}
EOF
  chmod 600 "$CONFIG_FILE"
}

prompt_for_preference() {
  local enabled=""
  local remember=""

  if [[ "${FORCE_PROMPT}" -eq 0 ]] && [[ -f "$CONFIG_FILE" ]]; then
    # The config file already stores the user's previous decision.
    return 0
  fi

  if [[ ! -t 0 ]]; then
    warn "No interactive terminal detected; skipping AWS integration setup."
    save_preference false
    return 1
  fi

  echo
  echo "=================================================="
  echo "AWS Setup"
  echo
  echo "This step registers the machine with the AWS SSM fleet"
  echo "and prepares future S3 uploads for benchmark results."
  echo
  read -rp "Would you like to enable AWS integration? [Y/n]: " enabled
  enabled="${enabled:-Y}"
  if [[ "$enabled" =~ ^[Nn]$ ]]; then
    read -rp "Remember this choice for future runs? [Y/n]: " remember
    remember="${remember:-Y}"
    if [[ "$remember" =~ ^[Yy]$ ]]; then
      save_preference false
      ok "AWS setup disabled by user preference."
    else
      ok "AWS setup skipped for this run."
    fi
    return 1
  fi

  read -rp "Remember this choice for future runs? [Y/n]: " remember
  remember="${remember:-Y}"
  if [[ "$remember" =~ ^[Yy]$ ]]; then
    save_preference true
    ok "AWS setup enabled and preference saved."
  else
    ok "AWS setup enabled for this run only."
  fi
  return 0
}

install_ssm_agent() {
  if dpkg -s "$SSM_AGENT_PACKAGE" >/dev/null 2>&1 || have amazon-ssm-agent; then
    ok "SSM Agent already installed."
    return 0
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "Would install Amazon SSM Agent"
    return 0
  fi

  mkdir -p "$SSM_AGENT_DIR"
  log "Installing Amazon SSM Agent..."
  if ! have curl; then
    log "curl not found; installing curl first..."
    run_cmd apt-get update -qq
    run_cmd apt-get install -y -qq curl
  fi

  curl -fsSL "https://s3.amazonaws.com/ec2-downloads-windows/SSMAgent/latest/debian_amd64/amazon-ssm-agent.deb" \
    -o "$SSM_AGENT_DEB"
  run_cmd dpkg -i "$SSM_AGENT_DEB" || run_cmd apt-get install -f -y -qq
  ok "SSM Agent installed."
}

register_ssm_agent() {
  local reg_file="/var/lib/amazon/ssm/registration"

  # Already registered: skip, but say so explicitly (with the saved identity)
  # instead of silently moving on.
  if [[ -f "$reg_file" ]]; then
    local reg_id="" reg_region=""
    reg_id=$(grep -o '"ManagedInstanceID" *: *"[^"]*"' "$reg_file" 2>/dev/null | sed 's/.*: *"//; s/"$//') || true
    reg_region=$(grep -o '"Region" *: *"[^"]*"' "$reg_file" 2>/dev/null | sed 's/.*: *"//; s/"$//') || true
    if [[ -n "$reg_id" ]]; then
      ok "Machine already registered with AWS SSM (instance: ${reg_id}${reg_region:+, region: ${reg_region}}). Skipping registration."
    else
      ok "Machine already registered with AWS SSM. Skipping registration."
    fi
    return 0
  fi

  # First-time registration: take the activation details from the environment
  # (AWS_SSM_CODE / AWS_SSM_ID), or ask for them when a terminal is available.
  if [[ -z "$SSM_CODE" || -z "$SSM_ID" ]] && [[ -t 0 && "$DRY_RUN" -eq 0 ]]; then
    echo
    echo "First-time SSM registration — enter the hybrid activation details"
    echo "(AWS console → Systems Manager → Hybrid activations). Press Enter to skip."
    read -rp "  Activation code: " SSM_CODE
    read -rp "  Activation ID:   " SSM_ID
    if [[ -n "$SSM_CODE" && -n "$SSM_ID" ]]; then
      local region_in=""
      read -rp "  Region [${SSM_REGION}]: " region_in
      SSM_REGION="${region_in:-$SSM_REGION}"
    fi
  fi

  if [[ -z "$SSM_CODE" || -z "$SSM_ID" ]]; then
    warn "SSM registration skipped — no activation details (set AWS_SSM_CODE and AWS_SSM_ID, or enter them at the prompt). The agent is installed but NOT registered."
    return 0
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "Would register the machine with AWS SSM using the provided registration details"
    return 0
  fi

  log "Registering the machine with AWS SSM (region: ${SSM_REGION})..."
  run_cmd amazon-ssm-agent -register -code "$SSM_CODE" -id "$SSM_ID" -region "$SSM_REGION" >/dev/null 2>&1 || \
    fail "SSM registration failed. Verify the registration code, instance ID, and region."
  ok "SSM registration completed."
}

validate_ssm_agent() {
  if ! have amazon-ssm-agent; then
    fail "amazon-ssm-agent is not available after installation."
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "Would ensure the SSM service is running"
    return 0
  fi

  if run_cmd systemctl is-active --quiet amazon-ssm-agent 2>/dev/null; then
    ok "SSM service running."
    return 0
  fi

  log "Starting Amazon SSM Agent service..."
  run_cmd service amazon-ssm-agent start >/dev/null 2>&1 || run_cmd systemctl start amazon-ssm-agent >/dev/null 2>&1 || \
    fail "Failed to start the Amazon SSM Agent service."
  ok "SSM service running."
}

install_aws_cli() {
  if have aws; then
    ok "AWS CLI already installed ($(aws --version 2>&1 | head -1)). Skipping."
    return 0
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "Would install AWS CLI v2 (official installer) to /usr/local/bin/aws"
    return 0
  fi

  log "Installing AWS CLI v2..."
  if ! have unzip; then
    run_cmd apt-get update -qq
    run_cmd apt-get install -y -qq unzip
  fi
  local tmp="/tmp/awscli-install"
  mkdir -p "$tmp"
  if curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "$tmp/awscliv2.zip" \
      && unzip -q -o "$tmp/awscliv2.zip" -d "$tmp" \
      && run_cmd "$tmp/aws/install" --update >/dev/null; then
    ok "AWS CLI installed: $(aws --version 2>&1 | head -1)"
  else
    warn "AWS CLI installation failed — continuing (the harness S3 uploads use boto3, not the CLI)."
  fi
  rm -rf "$tmp"
}

# Report whether benchmark-result uploads will actually work from this box:
# are credentials present (the SSM agent maintains rotating ones for hybrid-
# registered machines in ~/.aws/credentials), and can this identity reach the
# results bucket. Read-only — never writes to the bucket.
validate_s3_access() {
  local bucket="${AWS_RESULTS_BUCKET:-cw-genai-bm-results}"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "Would validate AWS identity and access to s3://${bucket}"
    return 0
  fi

  if have aws; then
    local ident=""
    if ident=$(aws sts get-caller-identity --query Arn --output text --region "$SSM_REGION" 2>/dev/null); then
      ok "AWS credentials valid (identity: ${ident})"
    else
      warn "No usable AWS credentials (checked env and ~/.aws). S3 publishing will fail until credentials are provided."
      return 0
    fi
    if aws s3 ls "s3://${bucket}" --page-size 1 --region "$SSM_REGION" >/dev/null 2>&1; then
      ok "S3 access confirmed: s3://${bucket} is reachable — benchmark uploads will work."
    else
      warn "s3://${bucket} not listable by this identity. Uploads need s3:PutObject on that bucket — ask the AWS admin to grant it to the identity above (or provide dedicated upload credentials)."
    fi
    return 0
  fi

  if python3 -c 'import boto3' 2>/dev/null; then
    python3 - "$bucket" <<'PYEOF'
import sys
import boto3
bucket = sys.argv[1]
try:
    arn = boto3.client("sts").get_caller_identity()["Arn"]
    print(f"[OK] AWS credentials valid (identity: {arn})")
except Exception as exc:
    print(f"[WARN] No usable AWS credentials: {exc}")
    sys.exit(0)
try:
    boto3.client("s3").list_objects_v2(Bucket=bucket, MaxKeys=1)
    print(f"[OK] S3 access confirmed: s3://{bucket} is reachable — benchmark uploads will work.")
except Exception:
    print(f"[WARN] s3://{bucket} not listable by this identity. Uploads need s3:PutObject on that bucket.")
PYEOF
    return 0
  fi

  warn "Cannot validate S3 access: neither the AWS CLI nor python3+boto3 is available on this host."
}

run_aws_setup() {
  ensure_root_or_sudo

  if [[ "$CHECK_ONLY" -eq 1 ]]; then
    if dpkg -s "$SSM_AGENT_PACKAGE" >/dev/null 2>&1 || have amazon-ssm-agent; then
      ok "SSM Agent present."
    else
      warn "SSM Agent is not installed."
    fi

    if [[ -f /var/lib/amazon/ssm/registration ]]; then
      ok "Machine already registered."
    else
      warn "Machine is not yet registered."
    fi

    if run_cmd systemctl is-active --quiet amazon-ssm-agent 2>/dev/null; then
      ok "SSM service running."
    else
      warn "SSM service is not running."
    fi
    return 0
  fi

  install_ssm_agent
  register_ssm_agent
  validate_ssm_agent

  # S3 upload preparation: CLI for operators, then a read-only check that
  # reports whether result publishing will actually work from this box.
  install_aws_cli
  validate_s3_access
}

main() {
  local preference_status=2

  if [[ "$FORCE_PROMPT" -eq 1 ]]; then
    # The prompt's answer decides whether setup runs. Discarding it (the old
    # `prompt_for_preference || true`) left preference_status at its init
    # value, producing "enabled and preference saved" immediately followed by
    # "not enabled; skipping" — the setup body was never reached.
    if prompt_for_preference; then
      preference_status=0
    else
      preference_status=1
    fi
  else
    if load_saved_preference; then
      preference_status=0
      ok "AWS setup preference found (enabled). Skipping prompt."
    else
      preference_status=$?
      if [[ "$preference_status" -eq 1 ]]; then
        ok "AWS setup disabled by user preference."
        return 0
      fi
      if ! prompt_for_preference; then
        log "AWS integration is disabled; skipping AWS setup."
        return 0
      fi
      # prompt_for_preference returning success means the user enabled AWS
      # integration for this run, regardless of whether they chose to
      # persist that choice to CONFIG_FILE — trust the return value instead
      # of re-deriving it from a file that may not have been written.
      preference_status=0
    fi
  fi

  if [[ "$preference_status" -eq 0 ]]; then
    run_aws_setup
    return 0
  fi

  log "AWS integration not enabled; skipping AWS setup."
}

main "$@"

