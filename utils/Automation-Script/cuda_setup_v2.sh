#!/usr/bin/env bash
# =============================================================================
# cuda_setup.sh — Cogniware GPU Provisioning: Detect -> Choose -> Verify -> Setup
# =============================================================================
#
# A companion reference document (CUDA_SETUP_BEHAVIOR.md) describes all of
# this in prose with examples. This header is the same content in compact
# form, kept next to the code so the two can never drift apart silently.
#
# ---------------------------------------------------------------------------
# 1. WORKFLOW
# ---------------------------------------------------------------------------
#   GPU Instance -> Environment Detection -> User Choice -> Compatibility
#   Check -> Safe Setup (with snapshot) -> Validate -> [Rollback if needed]
#   -> Docker Benchmark Ready
#
# ---------------------------------------------------------------------------
# 2. CORE RULE — NO SILENT VERSION CHOICE
# ---------------------------------------------------------------------------
#   This script NEVER picks a CUDA version for you, and NEVER defaults to
#   "newest". Every run either:
#     (a) takes an explicit --cuda-version from the command line, or
#     (b) shows a numbered menu and waits for you to type a number.
#   With no terminal and no --cuda-version, the script stops with an error
#   rather than guessing. This applies even in --check-only mode.
#
# ---------------------------------------------------------------------------
# 3. DRIVER PRESERVATION RULE
# ---------------------------------------------------------------------------
#   Rented H100/H200 nodes arrive with a driver the cloud provider already
#   chose and validated against their GPU topology, NVLink fabric, and
#   firmware. The driver is NEVER upgraded automatically. It is only
#   touched after explicit confirmation (interactive "yes" or
#   --allow-driver-upgrade), and only when the requested CUDA version's
#   documented minimum driver genuinely requires it.
#
#   EXPLICIT DRIVER ALIGNMENT (opt-in): --align-driver, or answering "y"
#   at the alignment prompt shown after the interactive version menu, asks
#   for the driver to ALSO be upgraded to the branch NVIDIA pairs with the
#   chosen CUDA version (see DRIVER_ALIGNED table), even when the current
#   driver already meets that version's minimum floor. This request is
#   itself the explicit confirmation. Alignment never downgrades a driver
#   and is a no-op if the driver is already on (or newer than) the aligned
#   branch. A driver change always requires a reboot afterward.
#
# ---------------------------------------------------------------------------
# 4. "ALREADY COMPLIANT -> DO NOTHING" RULE  (idempotency)
# ---------------------------------------------------------------------------
#   Before changing ANYTHING, the script checks whether the system already
#   satisfies the request:
#     - If the EXACT requested CUDA version is already the active toolkit
#       AND the driver already meets that version's floor
#       -> decision = SKIP. No package operations run at all, not even
#          "update" or "reinstall". The script proceeds straight to
#          validation to prove the existing setup actually works, then exits.
#   This makes repeated runs of this script free — re-running it as part of
#   a bootstrap/CI pipeline with the SAME version already correct does not
#   reinstall, does not restart Docker, and does not touch the driver.
#   This rule ONLY fires when the request matches the active version. It is
#   a NO-OP filter for redundant re-runs, never an override of an explicit
#   choice: if you ask for a version that DIFFERS from what's active — via
#   --cuda-version, the interactive menu, or bootstrap.sh's CUDA menu — that
#   request is always evaluated on its own merits (TOOLKIT_ONLY install or
#   NEEDS_DRIVER_CONFIRM), even if the currently active version is otherwise
#   within the supported range. Per rule 2 above, an explicit version choice
#   is never silently downgraded back to "whatever's already there."
#
# ---------------------------------------------------------------------------
# 5. ROLLBACK ON FAILED UPGRADE  (state safety)
# ---------------------------------------------------------------------------
#   Before any install/upgrade action (toolkit OR driver), the script
#   takes a lightweight SNAPSHOT of current state:
#     - active CUDA symlink target
#     - list of currently-installed cuda-toolkit-* and nvidia-driver-* deb
#       packages with exact versions (via `dpkg -l`)
#   Snapshots are written to /var/lib/cogniware-cuda-setup/snapshot.<ts>
#   so they survive a script crash and can be inspected/used manually later.
#
#   If the install step fails, OR post-install validation fails (nvcc
#   missing, libcudart missing, nvidia-smi not responding, Docker GPU
#   passthrough fails), the script automatically:
#     a) Stops immediately — does not attempt further changes
#     b) Reinstalls the exact toolkit/driver packages from the snapshot
#     c) Restores the previous /usr/local/cuda symlink target
#     d) Re-validates that the ROLLED-BACK state is healthy
#     e) Reports clearly what failed, what was rolled back, and the exact
#        snapshot path for manual inspection if automatic rollback itself
#        could not fully complete
#
#   IMPORTANT LIMITATION (stated plainly, not hidden): a driver rollback
#   restores the previous driver PACKAGES, but like the original install,
#   a kernel-level driver swap is only guaranteed clean after a reboot.
#   The script will tell you explicitly if a reboot is needed to complete
#   a driver rollback — it will never silently claim a driver rollback is
#   "done" if a reboot is still pending.
#
# ---------------------------------------------------------------------------
# 6. COMPATIBILITY DATA
# ---------------------------------------------------------------------------
#   Minimum (floor):            Aligned (paired) branch:
#   CUDA 12.8 / 12.9 -> >= 570    CUDA 12.8 -> 570, CUDA 12.9 -> 575
#   CUDA 13.0 / 13.1 -> >= 580    CUDA 13.0 / 13.1 -> 580
#   CUDA 13.2 / 13.3 -> >= 595    CUDA 13.2 / 13.3 -> 595  (R595 production)
#   Source: NVIDIA CUDA Toolkit Release Notes + CUDA Forward Compatibility
#   guide. See the DRIVER_FLOOR and DRIVER_ALIGNED tables below for the
#   single source of truth.
#
#   THESE TABLES GO STALE. NVIDIA ships new toolkits and promotes new
#   production branches on its own schedule. Two ways to handle that without
#   editing this file blind:
#     --probe-versions     ask the apt repo what actually exists on this box
#     --driver-branch <N>  force a specific branch (still floor-checked)
#
# ---------------------------------------------------------------------------
# 6B. FABRIC MANAGER RULE  (HGX / NVSwitch systems)
# ---------------------------------------------------------------------------
#   On HGX baseboards (8-GPU H100/H200 SXM), GPUs are wired through NVSwitch
#   and NVIDIA Fabric Manager must be installed, VERSION-MATCHED to the
#   driver, and running — or the NVLink fabric never comes up. The failure
#   is quiet and nasty: nvidia-smi works, single-GPU jobs work, and only
#   multi-GPU NCCL/P2P collectives fail. So a driver upgrade that forgets
#   Fabric Manager looks successful and breaks exactly the multi-GPU
#   benchmark path it was performed for.
#   This script therefore: auto-detects NVSwitch; installs the matching
#   nvidia-fabricmanager-<branch> in the SAME run as any driver upgrade
#   (before the reboot) and enables it for boot; and on every run checks
#   that the installed Fabric Manager matches the running driver and that
#   the service is active. --no-fabric-manager opts out for systems where
#   it is managed externally.
#
# ---------------------------------------------------------------------------
# 7. USAGE
# ---------------------------------------------------------------------------
#   ./cuda_setup.sh                                  # interactive menu
#   ./cuda_setup.sh --cuda-version 12.8              # non-interactive
#   ./cuda_setup.sh --check-only                     # report only, zero changes
#   ./cuda_setup.sh --dry-run --cuda-version 13.1     # show plan, zero changes
#   ./cuda_setup.sh --cuda-version 13.1 --allow-driver-upgrade
#   ./cuda_setup.sh --cuda-version 13.3 --align-driver   # CUDA + paired driver
#   ./cuda_setup.sh --probe-versions                 # what's ACTUALLY available
#   ./cuda_setup.sh --cuda-version 13.2 --align-driver          # -> driver 595
#   ./cuda_setup.sh --cuda-version 13.2 --driver-branch 595 --align-driver
#   ./cuda_setup.sh --list-snapshots                 # show saved rollback points
#   ./cuda_setup.sh --rollback <snapshot-file>        # manually restore a snapshot
#
# ---------------------------------------------------------------------------
# 8. EXIT CODES
# ---------------------------------------------------------------------------
#   0 = environment ready (already compliant, newly installed, or
#       check-only/dry-run completed)
#   1 = a validation check failed and could not be fixed by rollback,
#       or a required driver upgrade was declined
#   2 = invalid arguments
# =============================================================================

# -E (errtrace) is required for the ERR trap defined below to fire inside
# shell FUNCTIONS. Without it, an unexpected failure inside e.g.
# detect_environment aborts the script with no message at all — which is
# exactly how a SIGPIPE bug once presented in the field.
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ===========================================================================
# SECTION 1 — COMPATIBILITY TABLE (single source of truth)
# ===========================================================================
# Per-version driver floors, not just per-family. CUDA 12.8/12.9 specifically
# need 570 (per NVIDIA's forward-compatibility package documentation, which
# states the 12.8 compat package is built from driver 570). CUDA 13.x sits
# at the documented 580 floor across its current minor releases.
# VERIFY BEFORE TRUSTING THE 13.2/13.3 ROWS. 12.8/12.9->570 and 13.0/13.1->580
# are long-standing documented values. The 13.2/13.3 -> 595 rows reflect the
# R595 production-branch recommendation (CUDA 13.2 Update 2 maps to Linux
# driver 595.71.05 or newer). NVIDIA's "CUDA Toolkit and Corresponding Driver
# Versions" table in the CUDA Toolkit Release Notes is the authority. Confirm
# what your apt repo actually publishes with:  --probe-versions
declare -A DRIVER_FLOOR=(
  ["12.8"]="570"
  ["12.9"]="570"
  ["13.0"]="580"
  ["13.1"]="580"
  ["13.2"]="595"
  ["13.3"]="595"
)
# Ordered list drives the menu — order here is exactly the menu order.
CUDA_MENU_ORDER=(12.8 12.9 13.0 13.1 13.2 13.3)

# Driver branch NVIDIA released ALONGSIDE each CUDA toolkit ("aligned"
# driver). DRIVER_FLOOR above is the documented MINIMUM that works;
# DRIVER_ALIGNED is the branch that ships with / is paired to that release.
# Used in two cases:
#   a) the user explicitly asks for alignment (--align-driver or the
#      interactive prompt after the version menu), or
#   b) a driver upgrade is unavoidable anyway (current driver below the
#      floor) — in which case we install the aligned branch for the
#      REQUESTED version instead of a hardcoded one.
# Alignment NEVER downgrades: if the current driver branch is newer than
# the aligned branch, the driver is left alone.
declare -A DRIVER_ALIGNED=(
  ["12.8"]="570"
  ["12.9"]="575"
  ["13.0"]="580"
  ["13.1"]="580"
  ["13.2"]="595"
  ["13.3"]="595"
)
# Recommended production target. Shown in the menu so nobody has to remember
# which row is the currently production-qualified combination. Purely
# informational — it is NEVER auto-selected (see CORE RULE 2, no silent
# version choice).
RECOMMENDED_CUDA_VERSION="13.2"
RECOMMENDED_NOTE="production branch: driver R595 + Fabric Manager 595 on HGX/NVSwitch"

CUDA_REPO_BASE_URL="https://developer.download.nvidia.com/compute/cuda/repos"
CUDA_KEYRING_DEB="cuda-keyring_1.1-1_all.deb"
# Fallback driver branch, used only if a version is somehow missing from
# DRIVER_ALIGNED (defensive — should never happen for supported versions).
DRIVER_PKG_FALLBACK="580"

# Where rollback snapshots are stored. Survives script crashes/reboots since
# it's a plain directory, not in-memory state.
SNAPSHOT_DIR="/var/lib/cogniware-cuda-setup"
VENV_DIR="${COGNIWARE_VENV_DIR:-$SCRIPT_DIR/venv}"

is_supported_version() {
  local v="$1"
  [[ -n "${DRIVER_FLOOR[$v]+x}" ]]
}

version_ge() {
  local lhs="$1" rhs="$2"
  local lhs_major="${lhs%%.*}" rhs_major="${rhs%%.*}"
  local lhs_minor="${lhs#*.}" rhs_minor="${rhs#*.}"
  lhs_minor="${lhs_minor%%.*}"; rhs_minor="${rhs_minor%%.*}"
  [[ "$lhs_minor" == "$lhs" ]] && lhs_minor=0
  [[ "$rhs_minor" == "$rhs" ]] && rhs_minor=0

  [[ "$lhs_major" =~ ^[0-9]+$ && "$lhs_minor" =~ ^[0-9]+$ ]] || return 1
  [[ "$rhs_major" =~ ^[0-9]+$ && "$rhs_minor" =~ ^[0-9]+$ ]] || return 1

  (( 10#$lhs_major > 10#$rhs_major )) && return 0
  (( 10#$lhs_major < 10#$rhs_major )) && return 1
  (( 10#$lhs_minor >= 10#$rhs_minor ))
}

# ===========================================================================
# SECTION 2 — ARGUMENT PARSING
# ===========================================================================
REQUESTED_CUDA_VERSION=""
CHECK_ONLY=0
DRY_RUN=0
ALLOW_DRIVER_UPGRADE=0
# Set via --align-driver (or the interactive prompt after the version menu):
# also bring the NVIDIA driver up to the branch aligned with the requested
# CUDA version (see DRIVER_ALIGNED), even if the current driver already
# meets that version's minimum floor. Passing the flag IS the explicit
# authorization to change the driver — no separate confirmation needed.
ALIGN_DRIVER=0
# Which driver branch an install action should target. Computed in
# decide_action() from DRIVER_ALIGNED for the requested version, or forced
# by --driver-branch.
TARGET_DRIVER_BRANCH=""
# --driver-branch <N>: force a specific driver branch instead of the table
# value. Exists so a corrected/newer branch can be used WITHOUT editing this
# script (e.g. NVIDIA publishes a new production branch after this file was
# written). Still subject to the floor check: a branch below the requested
# CUDA version's floor is rejected.
DRIVER_BRANCH_OVERRIDE=""
PROBE_VERSIONS=0
# Fabric Manager is REQUIRED on HGX/NVSwitch systems (8-GPU H100/H200 boards)
# and its version must match the driver. Auto-detected; --no-fabric-manager
# opts out for systems where it is handled externally.
SKIP_FABRIC_MANAGER=0
NVSWITCH_PRESENT=0
FABRIC_MANAGER_INSTALLED=0
FABRIC_MANAGER_VERSION=""
LIST_SNAPSHOTS=0
ROLLBACK_FILE=""

usage() {
  cat <<'EOF'
Cogniware GPU Provisioning — CUDA Setup

Usage:
  ./cuda_setup.sh [options]

Options:
  --cuda-version <ver>     CUDA version to install (e.g. 12.8, 13.1).
                             If omitted, an interactive menu is shown —
                             there is no automatic/default version.
  --check-only              Detect environment + show recommendation only.
                             Makes NO changes.
  --dry-run                 Show the exact planned actions. Makes NO changes.
  --allow-driver-upgrade    Pre-authorise a driver upgrade for unattended
                             runs, used only if the chosen CUDA version
                             requires a driver the current one doesn't meet.
  --align-driver            Also upgrade the NVIDIA driver to the branch
                             aligned with the chosen CUDA version (12.8->570,
                             12.9->575, 13.x->580), even when the current
                             driver already meets that version's minimum.
                             Passing this flag IS the driver-change
                             authorization. Never downgrades; no-op when the
                             driver is already on (or newer than) the aligned
                             branch. A driver change still requires a reboot.
  --driver-branch <N>       Force a specific NVIDIA driver branch (e.g. 595)
                             instead of this script's table value, without
                             editing the script. Still rejected if it is
                             below the chosen CUDA version's minimum.
  --probe-versions          Query the NVIDIA apt repo and print which driver
                             branches, CUDA toolkits and Fabric Manager
                             packages are ACTUALLY available on this box,
                             then exit. Makes no changes. Use this to verify
                             a version combination before committing to it.
  --no-fabric-manager       Skip Fabric Manager install/version-matching even
                             if NVSwitch is detected. Only use this if Fabric
                             Manager is managed outside this script.

Environment variables:
  COGNIWARE_FORCE_NVSWITCH=1   TEST ONLY. Pretend NVSwitch is present so the
                             Fabric Manager path can be exercised on hardware
                             without it. The FM service cannot start without
                             real NVSwitch hardware, so a service-inactive
                             failure is the expected outcome. Never set this
                             on a production HGX node.
  --list-snapshots          Show saved rollback snapshots and exit.
  --rollback <file>         Manually restore a specific snapshot file and exit.
  -h, --help                Show this help.

Examples:
  ./cuda_setup.sh
  ./cuda_setup.sh --check-only
  ./cuda_setup.sh --cuda-version 12.8
  ./cuda_setup.sh --dry-run --cuda-version 13.1
  ./cuda_setup.sh --cuda-version 13.1 --allow-driver-upgrade
  ./cuda_setup.sh --cuda-version 13.3 --align-driver   # CUDA + aligned driver together
  ./cuda_setup.sh --list-snapshots
  ./cuda_setup.sh --rollback /var/lib/cogniware-cuda-setup/snapshot.20260625-101500

Supported CUDA versions: 12.8, 12.9, 13.0, 13.1, 13.2, 13.3

Behavior notes:
  - If the system already has any supported version (12.8-13.3) active
    with a driver that satisfies it, running this script makes NO changes
    — it validates the existing setup and exits successfully.
  - Any failed install/upgrade is automatically rolled back to the last
    known good state (see SECTION 5 in the script header comment, or
    CUDA_SETUP_BEHAVIOR.md).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda-version)
      [[ -n "${2:-}" ]] || { echo "Error: --cuda-version needs a value" >&2; exit 2; }
      REQUESTED_CUDA_VERSION="$2"; shift 2 ;;
    --check-only) CHECK_ONLY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --allow-driver-upgrade) ALLOW_DRIVER_UPGRADE=1; shift ;;
    --align-driver) ALIGN_DRIVER=1; shift ;;
    --driver-branch)
      [[ -n "${2:-}" ]] || { echo "Error: --driver-branch needs a value (e.g. 595)" >&2; exit 2; }
      [[ "$2" =~ ^[0-9]{3}$ ]] || { echo "Error: --driver-branch expects a 3-digit branch number (e.g. 580, 595), got: $2" >&2; exit 2; }
      DRIVER_BRANCH_OVERRIDE="$2"; shift 2 ;;
    --probe-versions) PROBE_VERSIONS=1; shift ;;
    --no-fabric-manager) SKIP_FABRIC_MANAGER=1; shift ;;
    --list-snapshots) LIST_SNAPSHOTS=1; shift ;;
    --rollback)
      [[ -n "${2:-}" ]] || { echo "Error: --rollback needs a snapshot file path" >&2; exit 2; }
      ROLLBACK_FILE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
done

if [[ -n "$REQUESTED_CUDA_VERSION" ]] && ! is_supported_version "$REQUESTED_CUDA_VERSION"; then
  echo "Error: CUDA $REQUESTED_CUDA_VERSION is not supported by this script." >&2
  echo "Supported: ${CUDA_MENU_ORDER[*]}" >&2
  exit 2
fi

# ===========================================================================
# SECTION 3 — LOGGING
# ===========================================================================
if [[ -t 1 ]]; then
  C_RED=$'\033[31m'; C_GRN=$'\033[32m'; C_YEL=$'\033[33m'
  C_BLU=$'\033[34m'; C_CYN=$'\033[36m'; C_RST=$'\033[0m'; C_BLD=$'\033[1m'
else
  C_RED=""; C_GRN=""; C_YEL=""; C_BLU=""; C_CYN=""; C_RST=""; C_BLD=""
fi

LOG_FILE="/var/log/cogniware-cuda-setup.log"
PASS=0; FAIL=0

_log_file() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG_FILE" 2>/dev/null || true; }
log()  { printf '\n%s[ INFO ]%s %s\n' "$C_BLU" "$C_RST" "$*"; _log_file "INFO: $*"; }
ok()   { printf   '%s[  OK  ]%s %s\n' "$C_GRN" "$C_RST" "$*"; _log_file "OK: $*"; PASS=$((PASS+1)); }
warn() { printf   '%s[ WARN ]%s %s\n' "$C_YEL" "$C_RST" "$*" >&2; _log_file "WARN: $*"; }
fail() { printf   '%s[ FAIL ]%s %s\n' "$C_RED" "$C_RST" "$*" >&2; _log_file "FAIL: $*"; FAIL=$((FAIL+1)); }
die()  { printf   '%s[ STOP ]%s %s\n' "$C_RED" "$C_RST" "$*" >&2; _log_file "STOP: $*"; print_summary; exit 1; }
plan() { printf   '%s[ PLAN ]%s %s\n' "$C_CYN" "$C_RST" "$*"; _log_file "PLAN: $*"; }
hr()   { printf '%s\n' "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; }
have() { command -v "$1" >/dev/null 2>&1; }

print_summary() {
  hr; printf '%s%s SUMMARY%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  printf '  Passed : %s%d%s\n' "$C_GRN" "$PASS" "$C_RST"
  printf '  Failed : %s%d%s\n' "$C_RED" "$FAIL" "$C_RST"
  hr
}

# ---------------------------------------------------------------------------
# Fail-loudly guard
# ---------------------------------------------------------------------------
# With `set -e` a single unexpected non-zero status aborts this script with NO
# output at all, which is nearly undebuggable on a remote box. That really
# happened: a SIGPIPE inside a command substitution (exit 141) killed a run
# immediately after the detection banner, looking for all the world like a
# hang or a silent no-op. This trap turns any such abort into a report saying
# exactly which line and command failed. It does NOT fire for failures that
# are already handled (anything in an `if`, `&&`, `||`, or `! cmd` context),
# so intentional non-zero returns are unaffected.
on_unexpected_error() {
  local code=$?
  local line="${1:-?}" cmd="${2:-?}"
  # With errtrace the trap is inherited by subshells and command
  # substitutions too, so a single failure can report several times — and a
  # subshell failure that the CALLER handles (e.g. `if ! ( cmd ); then`)
  # isn't fatal at all. Report only from the top-level shell, where the
  # failure is genuinely aborting the run.
  [[ "${BASH_SUBSHELL:-0}" -eq 0 ]] || return 0
  printf '\n%s[ STOP ]%s Unexpected failure — exit status %s\n' "${C_RED:-}" "${C_RST:-}" "$code" >&2
  printf '        at line %s of %s\n' "$line" "${BASH_SOURCE[0]}" >&2
  printf '        failing command: %s\n' "$cmd" >&2
  if [[ "$code" == "141" ]]; then
    printf '        (141 = SIGPIPE: a pipeline reader exited while the writer was still\n' >&2
    printf '         producing output. Under set -o pipefail this fails the pipeline.)\n' >&2
  fi
  printf '        This run stopped here; no further changes were attempted.\n' >&2
  printf '        Log: %s\n\n' "${LOG_FILE:-/var/log/cogniware-cuda-setup.log}" >&2
  _log_file "STOP: unexpected failure exit=$code line=$line cmd=$cmd"
}
trap 'on_unexpected_error "$LINENO" "$BASH_COMMAND"' ERR

ensure_virtualenv() {
  hr
  log "STEP — Python virtual environment"

  have python3 || die "python3 is required to create the virtual environment. Install python3 and re-run."

  # Ubuntu splits the venv module out of the base Python install, so the
  # matching python3.x-venv package is required before `python3 -m venv` can work.
  local python3_version_raw
  local python3_version
  local venv_pkg
  python3_version_raw="$(python3 --version 2>&1 | awk '{print $2}')"
  if [[ "$python3_version_raw" =~ ^([0-9]+)\.([0-9]+) ]]; then
    python3_version="${BASH_REMATCH[1]}.${BASH_REMATCH[2]}"
    venv_pkg="python${python3_version}-venv"
  else
    die "Could not determine the active Python version from: $(python3 --version 2>&1)"
  fi

  if dpkg -s "$venv_pkg" >/dev/null 2>&1; then
    ok "Python venv package already installed: $venv_pkg"
  else
    if [[ "$DRY_RUN" == "1" || "$CHECK_ONLY" == "1" ]]; then
      plan "Install $venv_pkg for Python $python3_version"
    else
      log "Installing $venv_pkg..."
      apt_get update -qq
      apt_get install -y -qq "$venv_pkg"
      ok "Installed $venv_pkg"
    fi
  fi

  if [[ -x "$VENV_DIR/bin/python" && -f "$VENV_DIR/bin/activate" ]] \
     && "$VENV_DIR/bin/python" --version >/dev/null 2>&1 \
     && "$VENV_DIR/bin/python" -m pip --version >/dev/null 2>&1; then
    ok "Virtual environment already exists and is healthy. Skipping."
  else
    if [[ "$DRY_RUN" == "1" || "$CHECK_ONLY" == "1" ]]; then
      plan "Create Python virtual environment at $VENV_DIR"
      return
    fi

    log "Creating virtual environment at $VENV_DIR..."
    if ! python3 -m venv "$VENV_DIR" 2>/tmp/cogniware-venv.err; then
      if grep -qi "ensurepip.*not available\\|python3-venv" /tmp/cogniware-venv.err 2>/dev/null; then
        warn "Python ensurepip is unavailable for Python $python3_version; installing $venv_pkg and retrying."
        apt_get update -qq
        apt_get install -y -qq "$venv_pkg"
        if ! python3 -m venv "$VENV_DIR" 2>/tmp/cogniware-venv.err; then
          cat /tmp/cogniware-venv.err >&2 2>/dev/null || true
          die "Failed to create Python virtual environment at $VENV_DIR"
        fi
      else
        cat /tmp/cogniware-venv.err >&2 2>/dev/null || true
        die "Failed to create Python virtual environment at $VENV_DIR"
      fi
    fi
    ok "Virtual environment created and activated successfully."
  fi

  # shellcheck disable=SC1091
  if ! source "$VENV_DIR/bin/activate"; then
    die "Failed to activate Python virtual environment at $VENV_DIR"
  fi
  if ! python --version >/dev/null 2>&1; then
    die "Virtual environment activation failed: python --version did not work."
  fi
  if ! pip --version >/dev/null 2>&1; then
    die "Virtual environment activation failed: pip --version did not work."
  fi
  ok "Virtual environment activated and verified: $(python --version 2>&1)"
}

# ===========================================================================
# SECTION 3B — SNAPSHOT & ROLLBACK
# ===========================================================================
# A snapshot captures exactly enough state to undo an install/upgrade:
#   - which CUDA version /usr/local/cuda pointed to before we touched anything
#   - the exact dpkg package+version strings for any cuda-toolkit-* and
#     nvidia-driver-* packages currently installed
# It is a plain text file, not a filesystem snapshot — this script only
# ever adds/changes packages via apt, so "reinstall the exact previous
# package list" is a faithful undo for everything this script can break.
LAST_SNAPSHOT_FILE=""

ensure_snapshot_dir() {
  mkdir -p "$SNAPSHOT_DIR" 2>/dev/null || true
}

# Called immediately before any action that installs/changes toolkit or
# driver packages. Cheap and fast — just reads current dpkg/symlink state.
take_snapshot() {
  local reason="$1"
  ensure_snapshot_dir
  local ts; ts="$(date '+%Y%m%d-%H%M%S')"
  local file="${SNAPSHOT_DIR}/snapshot.${ts}"

  {
    echo "# Cogniware CUDA setup snapshot"
    echo "# Taken: $(date -Iseconds)"
    echo "# Reason: $reason"
    echo "PREVIOUS_CUDA_SYMLINK=$(readlink -f /usr/local/cuda 2>/dev/null || echo none)"
    echo "PREVIOUS_DRIVER_VERSION=${DRIVER_VERSION:-none}"
    echo "--- dpkg packages (cuda-toolkit-*, nvidia-driver-*, nvidia-container-toolkit) ---"
    dpkg -l 2>/dev/null | awk '/^ii/ && ($2 ~ /^cuda-toolkit-/ || $2 ~ /^nvidia-driver-/ || $2 ~ /^nvidia-container-toolkit/) {print $2"="$3}'
  } > "$file"

  LAST_SNAPSHOT_FILE="$file"
  ok "Snapshot saved: $file (reason: $reason)"
}

# ===========================================================================
# SECTION 3C — REPO PROBE (--probe-versions)
# ===========================================================================
# Answers "does this driver branch / CUDA version actually exist?" from the
# apt repo rather than from anyone's memory or a table in this file. Read-only:
# adds the NVIDIA keyring/repo if missing and runs `apt-get update`, but
# installs, purges and upgrades NOTHING.
probe_versions() {
  hr
  printf '%s%s AVAILABLE VERSIONS (from the NVIDIA apt repo — read-only)%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  hr

  # Subshell + guard: ensure_cuda_keyring can hard-fail (no network, no repo
  # mapping) and under `set -e` that would abort the probe with no output at
  # all. A probe must always report something, even if only "repo unreachable".
  local repo_ok=1
  if ! ( ensure_cuda_keyring ) >/dev/null 2>&1; then
    repo_ok=0
    warn "Could not add or refresh the NVIDIA CUDA apt repository (no network, proxy, or unsupported platform)."
    warn "The lists below therefore reflect only what is ALREADY in this box's apt cache — they may be incomplete."
    warn "Fix connectivity to developer.download.nvidia.com and re-run --probe-versions for authoritative results."
  fi
  apt_get update -qq 2>/dev/null || true

  echo
  printf '%sNVIDIA driver branches available:%s\n' "$C_BLD" "$C_RST"
  local drv
  drv="$(apt-cache search --names-only '^nvidia-driver-[0-9]+(-server)?$' 2>/dev/null \
        | awk '{print $1}' | grep -oE '[0-9]+' | sort -un | tr '\n' ' ')"
  if [[ -n "$drv" ]]; then
    echo "  $drv"
  else
    echo "  (none found — repo may not be configured for this platform)"
  fi

  echo
  printf '%sCUDA toolkit packages available:%s\n' "$C_BLD" "$C_RST"
  apt-cache search --names-only '^cuda-toolkit-[0-9]+-[0-9]+$' 2>/dev/null \
    | awk '{print "  "$1}' | sort -V || echo "  (none found)"

  echo
  printf '%sFabric Manager packages available (needed on HGX/NVSwitch):%s\n' "$C_BLD" "$C_RST"
  apt-cache search --names-only '^nvidia-fabricmanager-[0-9]+$' 2>/dev/null \
    | awk '{print "  "$1}' | sort -V || echo "  (none found)"

  echo
  printf '%sThis script'"'"'s expectations (verify against the lists above):%s\n' "$C_BLD" "$C_RST"
  local v
  for v in "${CUDA_MENU_ORDER[@]}"; do
    local pkg="cuda-toolkit-${v//./-}"
    local aligned="${DRIVER_ALIGNED[$v]:-$DRIVER_PKG_FALLBACK}"
    local tk_state drv_state
    if apt-cache show "$pkg" >/dev/null 2>&1; then
      tk_state="${C_GRN}available${C_RST} ($(apt-cache policy "$pkg" 2>/dev/null | awk '/Candidate:/{print $2}'))"
    else
      tk_state="${C_RED}NOT in repo${C_RST}"
    fi
    if resolve_driver_package "$aligned" >/dev/null 2>&1; then
      drv_state="${C_GRN}available${C_RST} ($(resolve_driver_package "$aligned"))"
    else
      drv_state="${C_RED}NOT in repo${C_RST}"
    fi
    printf '  CUDA %-5s toolkit: %-38s  floor %s / aligned driver %s: %s\n' \
      "$v" "$tk_state" "${DRIVER_FLOOR[$v]}" "$aligned" "$drv_state"
  done

  echo
  printf '%sCurrently installed:%s\n' "$C_BLD" "$C_RST"
  printf '  Driver:          %s\n' "${DRIVER_VERSION:-none}"
  printf '  Active CUDA:     %s\n' "${ACTIVE_CUDA_VERSION:-none}"
  printf '  NVSwitch/HGX:    %s\n' "$([[ "$NVSWITCH_PRESENT" == "1" ]] && echo "yes — Fabric Manager REQUIRED" || echo "not detected")"
  printf '  Fabric Manager:  %s\n' "${FABRIC_MANAGER_VERSION:-not installed}"
  hr
  if [[ "$repo_ok" == "1" ]]; then
    echo "  Read-only probe complete. No changes were made."
    echo "  If a version above shows NOT in repo, do not target it — pick one that"
    echo "  is available, or use --driver-branch <N> with a branch that exists."
  else
    echo "  Probe completed WITHOUT repo access — treat results as incomplete."
  fi
  hr
}

list_snapshots() {
  hr
  printf '%s%s SAVED ROLLBACK SNAPSHOTS%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  hr
  if [[ ! -d "$SNAPSHOT_DIR" ]] || ! ls "$SNAPSHOT_DIR"/snapshot.* >/dev/null 2>&1; then
    echo "  No snapshots found in $SNAPSHOT_DIR"
    hr
    return
  fi
  for f in "$SNAPSHOT_DIR"/snapshot.*; do
    echo "  $f"
    grep -E '^# (Taken|Reason)' "$f" | sed 's/^# /      /'
    echo
  done
  hr
}

# Reinstalls the exact package set recorded in a snapshot and restores the
# symlink. Used both automatically (on a failed upgrade) and manually via
# --rollback <file>.
restore_from_snapshot() {
  local file="$1"
  [[ -f "$file" ]] || die "Snapshot file not found: $file"

  hr
  log "Restoring previous known-good state from: $file"

  local prev_symlink prev_driver
  prev_symlink="$(grep '^PREVIOUS_CUDA_SYMLINK=' "$file" | cut -d= -f2-)"
  prev_driver="$(grep '^PREVIOUS_DRIVER_VERSION=' "$file" | cut -d= -f2-)"

  # Reinstall exact package versions recorded at snapshot time.
  local pkgs=()
  while IFS= read -r line; do
    [[ "$line" == \#* || -z "$line" ]] && continue
    pkgs+=("$line")
  done < <(sed -n '/^--- dpkg packages/,$p' "$file" | tail -n +2)

  if [[ "${#pkgs[@]}" -gt 0 ]]; then
    log "Reinstalling ${#pkgs[@]} package(s) at their snapshot versions..."
    ensure_apt_free
    if ! apt-get install -y -qq --allow-downgrades "${pkgs[@]}" 2>&1; then
      warn "Exact-version reinstall failed (packages may no longer be in the apt cache)."
      warn "Manual recovery needed. Snapshot file preserved at: $file"
      warn "Recorded previous state — CUDA symlink: ${prev_symlink:-none}, driver: ${prev_driver:-none}"
      return 1
    fi
    ok "Packages restored to snapshot versions"
  else
    log "Snapshot recorded no cuda-toolkit/nvidia-driver packages (none were installed before) — nothing to reinstall."
  fi

  # Restore the symlink regardless — this is instant and always safe to redo.
  if [[ -n "$prev_symlink" && "$prev_symlink" != "none" ]]; then
    ln -sfn "$prev_symlink" /usr/local/cuda
    ok "Restored /usr/local/cuda -> $prev_symlink"
  else
    rm -f /usr/local/cuda 2>/dev/null || true
    log "No previous CUDA symlink existed — removed /usr/local/cuda (matches pre-script state)"
  fi

  if [[ -n "$prev_driver" && "$prev_driver" != "none" && "$prev_driver" != "${DRIVER_VERSION:-}" ]]; then
    warn "──────────────────────────────────────────────────────────────"
    warn "Driver packages were restored to their previous versions, but"
    warn "the currently LOADED kernel driver may still be the new one"
    warn "until a reboot. Run 'sudo reboot' to complete the driver"
    warn "rollback, then verify with: nvidia-smi"
    warn "──────────────────────────────────────────────────────────────"
  fi

  ok "Rollback complete using snapshot: $file"
}

# Wraps an install action: snapshot before, and on ANY failure (the action
# itself failing, or post-action validation failing), automatically roll
# back and re-validate the rolled-back state before reporting.
run_with_rollback() {
  local description="$1"; shift
  local action_fn="$1"; shift
  local validate_fn="${1:-}"

  take_snapshot "before: $description"

  if ! "$action_fn"; then
    fail "$description failed during installation."
    attempt_auto_rollback "$description"
    return 1
  fi

  if [[ -n "$validate_fn" ]] && ! "$validate_fn"; then
    fail "$description completed but post-install validation failed."
    attempt_auto_rollback "$description"
    return 1
  fi

  return 0
}

attempt_auto_rollback() {
  local description="$1"
  hr
  warn "AUTOMATIC ROLLBACK TRIGGERED for: $description"
  warn "Reverting to the last known good state captured in: $LAST_SNAPSHOT_FILE"
  hr

  if restore_from_snapshot "$LAST_SNAPSHOT_FILE"; then
    log "Re-validating rolled-back environment..."
    if validate_installation_quiet; then
      ok "Rollback successful — environment is back to its previous working state."
    else
      fail "Rollback completed but the restored environment still fails validation."
      fail "Manual intervention required. Snapshot for reference: $LAST_SNAPSHOT_FILE"
    fi
  else
    fail "Automatic rollback could not fully complete."
    fail "Manual recovery needed using snapshot: $LAST_SNAPSHOT_FILE"
  fi
}

# ===========================================================================
# SECTION 4 — ENVIRONMENT DETECTION
# ===========================================================================
GPU_MODEL=""; GPU_COUNT=0
DRIVER_VERSION=""; DRIVER_MAJOR=""
ACTIVE_CUDA_VERSION=""
INSTALLED_CUDA_VERSIONS=()
OS_NAME=""; OS_VERSION=""; ARCH=""
DOCKER_INSTALLED=0
DOCKER_VERSION=""
NCT_INSTALLED=0

ubuntu_supported() {
  [[ "$OS_NAME" == "Ubuntu" ]] && version_ge "$OS_VERSION" "22.04"
}

cuda_repo_platform() {
  if [[ "$OS_NAME" != "Ubuntu" ]]; then
    return 1
  fi

  if version_ge "$OS_VERSION" "24.04"; then
    printf 'ubuntu2404'
  elif version_ge "$OS_VERSION" "22.04"; then
    printf 'ubuntu2204'
  else
    return 1
  fi
}

cuda_keyring_url() {
  local platform
  platform="$(cuda_repo_platform)" || return 1
  printf '%s/%s/%s/%s\n' "$CUDA_REPO_BASE_URL" "$platform" "x86_64" "$CUDA_KEYRING_DEB"
}

detect_environment() {
  hr
  log "Detecting current environment (read-only — no changes made here)"

  OS_NAME="$(lsb_release -is 2>/dev/null || echo unknown)"
  OS_VERSION="$(lsb_release -rs 2>/dev/null || echo unknown)"
  ARCH="$(uname -m)"

  if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    # Same pipefail/SIGPIPE caution as the NVSwitch block below: on an 8-GPU
    # box these queries emit one line per GPU, so `| head -1` can kill the
    # producer mid-write. Capture everything, then take the first line with
    # parameter expansion.
    local smi_names="" smi_drivers="" smi_list=""
    smi_names="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)"
    smi_drivers="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null || true)"
    smi_list="$(nvidia-smi -L 2>/dev/null || true)"
    GPU_MODEL="${smi_names%%$'\n'*}"
    DRIVER_VERSION="${smi_drivers%%$'\n'*}"
    DRIVER_MAJOR="${DRIVER_VERSION%%.*}"
    GPU_COUNT="$(grep -c '^GPU' <<<"$smi_list" 2>/dev/null || echo 0)"
    [[ -z "$smi_list" ]] && GPU_COUNT=0
  fi

  # /usr/local also carries a major-version-only symlink (e.g. cuda-12 -> cuda-12.8),
  # which previously showed up in this list as a bogus toolkit called "12".
  # Only accept real X.Y toolkit directories.
  local cuda_dir cuda_ver
  for cuda_dir in /usr/local/cuda-*; do
    [[ -d "$cuda_dir" ]] || continue
    cuda_ver="${cuda_dir##*cuda-}"
    [[ "$cuda_ver" =~ ^[0-9]+\.[0-9]+$ ]] || continue
    INSTALLED_CUDA_VERSIONS+=("$cuda_ver")
  done
  if [[ -L /usr/local/cuda ]]; then
    ACTIVE_CUDA_VERSION="$(readlink -f /usr/local/cuda 2>/dev/null | grep -oE '[0-9]+\.[0-9]+$' || true)"
  fi
  if [[ -z "$ACTIVE_CUDA_VERSION" ]] && have nvcc; then
    ACTIVE_CUDA_VERSION="$(nvcc --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}')"
  fi

  if have docker; then
    DOCKER_INSTALLED=1
    DOCKER_VERSION="$(docker --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
  fi

  # ---- NVSwitch / HGX detection -------------------------------------------
  # On HGX baseboards (the 8-GPU H100/H200 SXM systems) the GPUs are wired
  # through NVSwitch, and NVIDIA Fabric Manager must be running — at a
  # version matching the driver — or the fabric stays down and multi-GPU
  # NCCL/NVLink collectives fail. Any ONE of these signals is enough.
  #
  # CAREFUL WITH PIPES HERE (see the dpkg note further down): under
  # `set -o pipefail`, piping a large producer (lspci, dpkg -l, nvidia-smi -q)
  # into a reader that exits early (grep -q, awk ... exit, head -1) SIGPIPEs
  # the producer, fails the pipeline with 141, and under `set -e` aborts the
  # whole script with no message. So every check below captures output into a
  # variable FIRST and matches against it with a here-string — no pipes.
  local pci_out="" smi_query=""
  # TEST-ONLY override: COGNIWARE_FORCE_NVSWITCH=1 makes this script behave as
  # if NVSwitch were present, so the Fabric Manager code path can be exercised
  # on hardware that has none (e.g. a single-GPU PCIe box). It changes nothing
  # else. Never set this on a real HGX node — detection there is accurate and
  # forcing it only hides genuine detection problems.
  if [[ "${COGNIWARE_FORCE_NVSWITCH:-0}" == "1" ]]; then
    NVSWITCH_PRESENT=1
    warn "COGNIWARE_FORCE_NVSWITCH=1 is set — treating this system as NVSwitch/HGX for TESTING purposes."
    warn "Fabric Manager will be installed and checked as if a fabric were present. The FM service"
    warn "cannot actually start without NVSwitch hardware, so expect a service-inactive failure."
  else
    pci_out="$(lspci 2>/dev/null || true)"
    if [[ -n "$pci_out" ]] && grep -qi 'nvidia.*nvswitch' <<<"$pci_out"; then
      NVSWITCH_PRESENT=1
    elif [[ -d /proc/driver/nvidia-nvswitch ]] && compgen -G "/proc/driver/nvidia-nvswitch/devices/*" >/dev/null 2>&1; then
      NVSWITCH_PRESENT=1
    elif have nvidia-smi; then
      smi_query="$(nvidia-smi -q 2>/dev/null || true)"
      if [[ -n "$smi_query" ]] && grep -qi 'nvswitch' <<<"$smi_query"; then
        NVSWITCH_PRESENT=1
      fi
    fi
  fi

  # Fabric Manager present? Version matters as much as presence.
  # NOTE: `awk ... {print; exit}` on a dpkg -l pipe is exactly the SIGPIPE
  # trap described above — it aborted this script with a bare exit 141 on a
  # box that HAD Fabric Manager installed. awk here reads to EOF (no early
  # exit) and the first line is taken with a here-string instead.
  local fm_pkgs=""
  fm_pkgs="$(dpkg -l 2>/dev/null | awk '/^ii/ && $2 ~ /^nvidia-fabricmanager-/ {print $2" "$3}' || true)"
  if [[ -n "$fm_pkgs" ]]; then
    FABRIC_MANAGER_INSTALLED=1
    local fm_first="${fm_pkgs%%$'\n'*}"
    FABRIC_MANAGER_VERSION="${fm_first#* }"
  elif have nv-fabricmanager; then
    local fm_ver_out=""
    fm_ver_out="$(nv-fabricmanager --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' || true)"
    if [[ -n "$fm_ver_out" ]]; then
      FABRIC_MANAGER_INSTALLED=1
      FABRIC_MANAGER_VERSION="${fm_ver_out%%$'\n'*}"
    fi
  fi

  # dpkg -s, NOT `dpkg -l | grep -q`: under `set -o pipefail`, grep -q exiting
  # at the first match SIGPIPEs dpkg and fails the whole pipeline, making an
  # installed toolkit report as Missing in the detection table.
  if dpkg -s nvidia-container-toolkit >/dev/null 2>&1; then
    NCT_INSTALLED=1
  fi

  print_detection_report
}

print_detection_report() {
  hr
  printf '%s%s DETECTED ENVIRONMENT%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  hr
  printf '  GPU:                       %s\n'  "${GPU_MODEL:-Not detected}"
  printf '  GPU count:                 %s\n'  "${GPU_COUNT:-0}"
  printf '  Driver:                    %s\n'  "${DRIVER_VERSION:-Not detected}"
  printf '  Current CUDA (active):     %s\n'  "${ACTIVE_CUDA_VERSION:-None}"
  printf '  CUDA toolkits on disk:     %s\n'  "${INSTALLED_CUDA_VERSIONS[*]:-None}"
  printf '  Ubuntu version:            %s %s\n' "$OS_NAME" "$OS_VERSION"
  printf '  Architecture:              %s\n'  "$ARCH"
  printf '  Docker:                    %s\n'  "$([[ $DOCKER_INSTALLED -eq 1 ]] && echo "Installed ($DOCKER_VERSION)" || echo "Missing")"
  printf '  NVIDIA Container Toolkit:  %s\n'  "$([[ $NCT_INSTALLED -eq 1 ]] && echo "Installed" || echo "Missing")"
  printf '  NVSwitch / HGX baseboard:  %s\n'  "$([[ $NVSWITCH_PRESENT -eq 1 ]] && echo "Detected — Fabric Manager required" || echo "Not detected")"
  if [[ $NVSWITCH_PRESENT -eq 1 || $FABRIC_MANAGER_INSTALLED -eq 1 ]]; then
    printf '  Fabric Manager:            %s\n' "${FABRIC_MANAGER_VERSION:-Not installed}"
    # `systemctl is-active` PRINTS a state ("failed", "inactive") and also
    # exits non-zero for non-active states, so `$(... || echo fallback)`
    # printed both the state and the fallback on separate lines. Capture the
    # output, and only substitute a fallback when there is none.
    local fm_state=""
    fm_state="$(systemctl is-active nvidia-fabricmanager 2>/dev/null || true)"
    [[ -n "$fm_state" ]] || fm_state="inactive/absent"
    local fm_note=""
    if [[ "$NVSWITCH_PRESENT" -eq 0 && "$fm_state" != "active" ]]; then
      fm_note="   (expected — no NVSwitch on this system, so Fabric Manager has no fabric to manage)"
    fi
    printf '  Fabric Manager service:    %s%s\n' "$fm_state" "$fm_note"
  fi
  hr

  if ubuntu_supported; then
    log "Ubuntu $OS_VERSION is supported by this script (baseline: 22.04+)."
  else
    die "This script supports Ubuntu 22.04 or newer. Detected: $OS_NAME $OS_VERSION"
  fi
  if [[ "$ARCH" != "x86_64" ]]; then
    die "This script supports x86_64 only. Detected: $ARCH"
  fi
}

# ===========================================================================
# SECTION 5 — VERSION SELECTION (menu or flag — NEVER a silent default)
# ===========================================================================
show_menu_and_select() {
  hr
  printf '%s%s Select CUDA version to install/validate%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  hr
  local i=1
  for v in "${CUDA_MENU_ORDER[@]}"; do
    local floor="${DRIVER_FLOOR[$v]}"
    local aligned="${DRIVER_ALIGNED[$v]:-$DRIVER_PKG_FALLBACK}"
    local note=""
    if [[ -n "$DRIVER_MAJOR" ]]; then
      if [[ "$DRIVER_MAJOR" -ge "$floor" ]]; then
        note="  ${C_GRN}(compatible with current driver)${C_RST}"
      else
        note="  ${C_YEL}(needs driver >= $floor)${C_RST}"
      fi
    fi
    local rec=""
    [[ "$v" == "$RECOMMENDED_CUDA_VERSION" ]] && rec="  ${C_CYN}<- recommended (${RECOMMENDED_NOTE})${C_RST}"
    printf '  %d) CUDA %-6s [aligned driver: %s] %s%s\n' "$i" "$v" "$aligned" "$note" "$rec"
    i=$((i+1))
  done
  hr
  printf '  0) Cancel — make no changes\n'
  hr

  local choice
  if [[ ! -t 0 ]]; then
    die "No CUDA version specified and no terminal available for the interactive menu. Re-run with --cuda-version <ver> for unattended use."
  fi

  while true; do
    read -rp "Enter choice [0-${#CUDA_MENU_ORDER[@]}]: " choice
    if [[ "$choice" == "0" ]]; then
      log "Cancelled by user. No changes made."
      exit 0
    fi
    if [[ "$choice" =~ ^[0-9]+$ ]] && (( choice >= 1 && choice <= ${#CUDA_MENU_ORDER[@]} )); then
      REQUESTED_CUDA_VERSION="${CUDA_MENU_ORDER[$((choice-1))]}"
      break
    fi
    warn "Invalid choice '$choice'. Please enter a number from the list."
  done
}

# Offered interactively right after the version menu (never in unattended
# runs — those must opt in explicitly via --align-driver). Only asked when
# it would actually change something: driver present, meets the floor for
# the chosen version (below-floor already forces the driver path), and is
# on an OLDER branch than the aligned one. Saying "y" here is the explicit
# driver-change authorization, same as passing --align-driver.
maybe_offer_driver_alignment() {
  [[ "$ALIGN_DRIVER" == "1" ]] && return 0          # already requested via flag
  [[ -t 0 ]] || return 0                            # unattended: never prompt
  [[ "$CHECK_ONLY" == "1" ]] && return 0            # report-only: nothing to offer
  [[ -n "$DRIVER_MAJOR" ]] || return 0              # no driver: forced path anyway

  local floor="${DRIVER_FLOOR[$REQUESTED_CUDA_VERSION]}"
  local aligned="${DRIVER_ALIGNED[$REQUESTED_CUDA_VERSION]:-$DRIVER_PKG_FALLBACK}"
  # Below the floor -> driver upgrade is already mandatory; skip the offer.
  (( 10#$DRIVER_MAJOR >= 10#$floor )) || return 0
  # Already on (or newer than) the aligned branch -> nothing to align.
  (( 10#$DRIVER_MAJOR < 10#$aligned )) || return 0

  hr
  echo "  Current driver:  ${DRIVER_VERSION} (branch ${DRIVER_MAJOR}) — meets the minimum for CUDA ${REQUESTED_CUDA_VERSION}."
  echo "  Aligned driver:  branch ${aligned} (the driver NVIDIA pairs with CUDA ${REQUESTED_CUDA_VERSION})."
  echo
  echo "  You can keep the current driver (default, no reboot needed) or also"
  echo "  upgrade the driver to branch ${aligned} so driver and CUDA are aligned"
  echo "  (requires a reboot after installation)."
  hr
  local reply
  read -rp "  Also upgrade the driver to the aligned branch ${aligned}? [y/N]: " reply
  if [[ "$reply" =~ ^[Yy]([Ee][Ss])?$ ]]; then
    ALIGN_DRIVER=1
    log "Driver alignment selected: driver will be upgraded to branch ${aligned} (reboot required)."
  else
    log "Keeping current driver ${DRIVER_VERSION}. Only the CUDA toolkit will change."
  fi
}

resolve_target_version() {
  if [[ -n "$REQUESTED_CUDA_VERSION" ]]; then
    log "CUDA version specified via --cuda-version: $REQUESTED_CUDA_VERSION"
    return
  fi
  # No flag given -> ALWAYS show the menu. No default is ever chosen here.
  show_menu_and_select
  log "Selected CUDA version: $REQUESTED_CUDA_VERSION"
  maybe_offer_driver_alignment
}

# ===========================================================================
# SECTION 6 — COMPATIBILITY DECISION
# ===========================================================================
DECISION=""; DECISION_REASON=""

# Returns 0 (true) if the version string is inside our supported range
# (12.8 through 13.3) — used for the "already compliant, do nothing" rule.
is_in_supported_range() {
  local v="$1"
  [[ -n "$v" ]] && is_supported_version "$v"
}

decide_action() {
  hr
  local floor="${DRIVER_FLOOR[$REQUESTED_CUDA_VERSION]}"
  local aligned="${DRIVER_ALIGNED[$REQUESTED_CUDA_VERSION]:-$DRIVER_PKG_FALLBACK}"
  # Any driver install performed for this request targets the branch aligned
  # with the REQUESTED CUDA version — never a hardcoded one. --driver-branch
  # overrides the table (for when NVIDIA has moved on since this file was
  # written), but is still floor-checked so it can't select a branch that
  # cannot run the requested toolkit.
  TARGET_DRIVER_BRANCH="$aligned"
  if [[ -n "$DRIVER_BRANCH_OVERRIDE" ]]; then
    if (( 10#$DRIVER_BRANCH_OVERRIDE < 10#$floor )); then
      die "--driver-branch $DRIVER_BRANCH_OVERRIDE is below the minimum driver ($floor) documented for CUDA $REQUESTED_CUDA_VERSION. Pick a branch >= $floor, or choose a different CUDA version."
    fi
    TARGET_DRIVER_BRANCH="$DRIVER_BRANCH_OVERRIDE"
    aligned="$DRIVER_BRANCH_OVERRIDE"
    log "Driver branch overridden via --driver-branch: $TARGET_DRIVER_BRANCH (table value was ${DRIVER_ALIGNED[$REQUESTED_CUDA_VERSION]:-$DRIVER_PKG_FALLBACK})"
  fi
  log "Checking compatibility: driver ${DRIVER_VERSION:-none} vs CUDA $REQUESTED_CUDA_VERSION (needs >= $floor, aligned branch: $aligned)"

  # ---------------------------------------------------------------------
  # Driver ALIGNMENT pre-checks (only relevant when --align-driver / the
  # interactive alignment prompt opted in). Alignment never downgrades and
  # is a no-op when already on the aligned branch — resolve both cases
  # here so the rest of the decision tree can treat ALIGN_DRIVER=1 as
  # "a driver change is genuinely wanted AND needed".
  # ---------------------------------------------------------------------
  if [[ "$ALIGN_DRIVER" == "1" && -n "$DRIVER_MAJOR" ]]; then
    if (( 10#$DRIVER_MAJOR > 10#$aligned )); then
      warn "Driver ${DRIVER_VERSION} (branch ${DRIVER_MAJOR}) is NEWER than the branch aligned with CUDA ${REQUESTED_CUDA_VERSION} (${aligned})."
      warn "Alignment never downgrades a driver — keeping the current driver."
      ALIGN_DRIVER=0
    elif [[ "$DRIVER_MAJOR" == "$aligned" ]]; then
      ok "Driver ${DRIVER_VERSION} is already on the branch aligned with CUDA ${REQUESTED_CUDA_VERSION} (${aligned}). No driver change needed."
      ALIGN_DRIVER=0
    fi
  fi

  # ---------------------------------------------------------------------
  # RULE: "already compliant -> do nothing"
  # Fires ONLY when the REQUESTED version IS the currently active one —
  # i.e. nothing was actually asked to change — and the driver meets its
  # floor. This is a no-op filter for redundant re-runs (e.g. a bootstrap/CI
  # pipeline re-validating an already-correct box), never an override of an
  # explicit choice: if the requested version DIFFERS from what's active,
  # that request falls through to the normal floor check below and is
  # installed/upgraded (or flagged for driver confirmation) on its own
  # merits, regardless of whether the currently active version was itself
  # "good enough".
  # ---------------------------------------------------------------------
  # NOTE: the SKIP rule is additionally guarded on ALIGN_DRIVER — if the user
  # explicitly asked for the driver to be aligned and it isn't yet (checked
  # above), "already compliant" no longer holds and the driver path runs.
  if [[ "$REQUESTED_CUDA_VERSION" == "$ACTIVE_CUDA_VERSION" && "$ALIGN_DRIVER" != "1" ]] && is_in_supported_range "$ACTIVE_CUDA_VERSION"; then
    local active_floor="${DRIVER_FLOOR[$ACTIVE_CUDA_VERSION]}"
    if [[ -n "$DRIVER_MAJOR" && "$DRIVER_MAJOR" -ge "$active_floor" ]]; then
      DECISION="SKIP"
      DECISION_REASON="CUDA $REQUESTED_CUDA_VERSION is already installed, active, and the driver supports it. No action needed."
      return
    fi
  fi

  if [[ -z "$DRIVER_MAJOR" ]]; then
    DECISION="NEEDS_DRIVER_CONFIRM"
    DECISION_REASON="No NVIDIA driver detected. A driver must be installed before CUDA $REQUESTED_CUDA_VERSION can work."
    return
  fi

  if [[ "$DRIVER_MAJOR" -ge "$floor" ]]; then
    if [[ "$ALIGN_DRIVER" == "1" ]]; then
      DECISION="NEEDS_DRIVER_CONFIRM"
      DECISION_REASON="Driver $DRIVER_VERSION meets the minimum for CUDA $REQUESTED_CUDA_VERSION, but driver alignment was explicitly requested — upgrading the driver to branch $aligned along with the toolkit."
    else
      DECISION="TOOLKIT_ONLY"
      DECISION_REASON="Driver $DRIVER_VERSION already satisfies CUDA $REQUESTED_CUDA_VERSION (needs >= $floor). Installing/updating the CUDA Toolkit only — driver will not be touched. (Use --align-driver to also upgrade the driver to branch $aligned.)"
    fi
  else
    DECISION="NEEDS_DRIVER_CONFIRM"
    DECISION_REASON="Driver $DRIVER_VERSION is below the minimum ($floor+) required for CUDA $REQUESTED_CUDA_VERSION. A driver upgrade to branch $aligned is required and must be explicitly confirmed."
  fi
}

print_decision() {
  hr
  printf '%s%s COMPATIBILITY DECISION%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  hr
  printf '  Current driver:        %s\n' "${DRIVER_VERSION:-none}"
  printf '  Current active CUDA:   %s\n' "${ACTIVE_CUDA_VERSION:-none}"
  printf '  Requested CUDA:        %s\n' "$REQUESTED_CUDA_VERSION"
  printf '  Required driver floor: %s+\n' "${DRIVER_FLOOR[$REQUESTED_CUDA_VERSION]}"
  printf '  Aligned driver branch: %s%s\n' "${DRIVER_ALIGNED[$REQUESTED_CUDA_VERSION]:-$DRIVER_PKG_FALLBACK}" \
    "$([[ "$DECISION" == "NEEDS_DRIVER_CONFIRM" ]] && echo "  <- driver install target" || true)"
  printf '  Decision:              %s%s%s\n' "$C_BLD" "$DECISION" "$C_RST"
  printf '  Reason:                %s\n' "$DECISION_REASON"
  hr
}

# ===========================================================================
# SECTION 7 — APT LOCK HANDLING
# ===========================================================================
is_apt_locked() {
  local locks=(/var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/lib/apt/lists/lock /var/cache/apt/archives/lock)
  for f in "${locks[@]}"; do [[ -e "$f" ]] && fuser "$f" >/dev/null 2>&1 && return 0; done
  pgrep -x unattended-upgr >/dev/null 2>&1 && return 0
  return 1
}
neutralize_background_apt() {
  log "Disabling background package services so installs never block on them..."
  systemctl stop unattended-upgrades.service apt-daily.service apt-daily-upgrade.service 2>/dev/null || true
  systemctl disable apt-daily.timer apt-daily-upgrade.timer 2>/dev/null || true
  systemctl mask apt-daily.timer apt-daily-upgrade.timer 2>/dev/null || true
  pkill -9 -x unattended-upgr 2>/dev/null || true
  sleep 2
  ok "Background apt services neutralized"
}
ensure_apt_free() {
  is_apt_locked || return 0
  log "Package manager is locked — taking control instead of waiting indefinitely."
  neutralize_background_apt
  local waited=0
  while is_apt_locked; do
    if (( waited >= 30 )); then
      warn "Lock still present with no active owner — clearing stale lock files."
      rm -f /var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/lib/apt/lists/lock /var/cache/apt/archives/lock
      dpkg --configure -a 2>/dev/null || true
      break
    fi
    sleep 3; waited=$((waited+3))
  done
  ok "Package manager is free"
}
apt_get() {
  ensure_apt_free
  if ! apt-get "$@"; then
    warn "apt-get $1 hit an error — clearing locks and retrying once..."
    neutralize_background_apt
    apt-get "$@"
  fi
}

# ===========================================================================
# SECTION 8 — ACTIONS
# ===========================================================================
ensure_cuda_keyring() {
  local repo_platform keyring_url
  repo_platform="$(cuda_repo_platform)" || die "No NVIDIA CUDA apt repository mapping for $OS_NAME $OS_VERSION"
  keyring_url="$(cuda_keyring_url)"

  if ! dpkg -l 2>/dev/null | grep -q cuda-keyring \
    || ! grep -Rqs "cuda/repos/${repo_platform}/" /etc/apt/sources.list /etc/apt/sources.list.d 2>/dev/null; then
    log "Adding NVIDIA CUDA apt repository for ${repo_platform}..."
    local keyring_deb="/tmp/cuda-keyring.deb"
    wget -q "$keyring_url" -O "$keyring_deb"
    ensure_apt_free
    dpkg -i "$keyring_deb"
    apt_get update -qq
  fi
}

_do_install_toolkit() {
  ensure_cuda_keyring
  local pkg="cuda-toolkit-$(echo "$REQUESTED_CUDA_VERSION" | tr '.' '-')"
  log "Installing $pkg (does not affect the installed driver)..."
  apt_get install -y -qq "$pkg" || return 1
  ok "CUDA Toolkit $REQUESTED_CUDA_VERSION installed at /usr/local/cuda-${REQUESTED_CUDA_VERSION}"

  local priority; priority="$(echo "$REQUESTED_CUDA_VERSION" | tr -d '.')"
  update-alternatives --install /usr/local/cuda cuda "/usr/local/cuda-${REQUESTED_CUDA_VERSION}" "$priority" 2>/dev/null || true
  update-alternatives --set cuda "/usr/local/cuda-${REQUESTED_CUDA_VERSION}" 2>/dev/null || \
    ln -sfn "/usr/local/cuda-${REQUESTED_CUDA_VERSION}" /usr/local/cuda
  ok "Active CUDA set to ${REQUESTED_CUDA_VERSION}"

  cat > /etc/profile.d/cuda.sh << 'EOF'
export CUDA_HOME="/usr/local/cuda"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
EOF
  chmod 644 /etc/profile.d/cuda.sh
  export CUDA_HOME="/usr/local/cuda"
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
  ok "Environment configured in /etc/profile.d/cuda.sh"
}

_validate_toolkit_install() {
  validate_core_silent "$REQUESTED_CUDA_VERSION"
}

# Public entry point: snapshots first, installs, validates, and on ANY
# failure automatically restores the snapshot. This is the function that
# satisfies the "rollback to last known good state" requirement for the
# toolkit-only path.
action_install_toolkit_only() {
  hr
  log "ACTION: Installing CUDA Toolkit $REQUESTED_CUDA_VERSION only (driver untouched)"

  if [[ "$DRY_RUN" == "1" ]]; then
    plan "Take rollback snapshot of current package state"
    plan "apt-get install cuda-toolkit-$(echo "$REQUESTED_CUDA_VERSION" | tr '.' '-')"
    plan "update-alternatives --set cuda -> /usr/local/cuda-${REQUESTED_CUDA_VERSION}"
    plan "write /etc/profile.d/cuda.sh"
    plan "Validate; if anything fails, auto-restore the snapshot taken above"
    return
  fi

  if ! run_with_rollback "CUDA Toolkit $REQUESTED_CUDA_VERSION install" _do_install_toolkit _validate_toolkit_install; then
    die "CUDA Toolkit $REQUESTED_CUDA_VERSION installation failed and was rolled back. See [FAIL]/[WARN] lines above for details. Snapshot retained at: $LAST_SNAPSHOT_FILE"
  fi
}

confirm_driver_upgrade() {
  hr
  printf '%s%s DRIVER UPGRADE REQUIRED%s\n' "$C_BLD" "$C_YEL" "$C_RST"
  hr
  if [[ "$ALIGN_DRIVER" == "1" ]]; then
    echo "  Driver alignment requested: CUDA $REQUESTED_CUDA_VERSION pairs with driver branch ${TARGET_DRIVER_BRANCH}."
  else
    echo "  CUDA $REQUESTED_CUDA_VERSION needs driver ${DRIVER_FLOOR[$REQUESTED_CUDA_VERSION]}+ (installing aligned branch ${TARGET_DRIVER_BRANCH})."
  fi
  echo "  Current driver: ${DRIVER_VERSION:-none}"
  echo
  echo "  This can affect GPU topology reporting, NVLink behaviour, multi-GPU"
  echo "  communication (NCCL/P2P), and any provider-side tooling tied to the"
  echo "  current driver. This node's driver was likely chosen and validated"
  echo "  by your cloud provider for this exact hardware."
  hr

  if [[ "$ALIGN_DRIVER" == "1" ]]; then
    # --align-driver (or a "y" at the interactive alignment prompt) IS the
    # explicit driver-change authorization — asking again would be redundant.
    log "Driver change explicitly authorised via driver alignment request. Proceeding."
    return 0
  fi
  if [[ "$ALLOW_DRIVER_UPGRADE" == "1" ]]; then
    log "Driver upgrade pre-authorised via --allow-driver-upgrade. Proceeding."
    return 0
  fi
  if [[ ! -t 0 ]]; then
    die "Driver upgrade required but no terminal to confirm and --allow-driver-upgrade not set."
  fi
  read -rp "  Type 'yes' to authorise the driver upgrade, anything else to abort: " reply
  [[ "$reply" == "yes" ]] || die "Driver upgrade declined. No changes made. Choose a CUDA version compatible with the current driver instead."
  log "User confirmed. Proceeding with driver upgrade."
}

# Resolves which apt package delivers a given driver branch. The NVIDIA CUDA
# repo publishes different flavors per branch (-server, plain, and the
# cuda-drivers meta-package) — probe in order of preference so an aligned
# branch like 575 works even if its -server flavor isn't published.
resolve_driver_package() {
  local branch="$1" cand
  for cand in "nvidia-driver-${branch}-server" "nvidia-driver-${branch}" "cuda-drivers-${branch}"; do
    if apt-cache show "$cand" >/dev/null 2>&1; then
      printf '%s' "$cand"
      return 0
    fi
  done
  return 1
}

action_install_driver() {
  local target_branch="${TARGET_DRIVER_BRANCH:-$DRIVER_PKG_FALLBACK}"
  hr
  log "ACTION: Installing NVIDIA driver branch ${target_branch} (aligned with CUDA $REQUESTED_CUDA_VERSION)"

  if [[ "$DRY_RUN" == "1" ]]; then
    plan "Take rollback snapshot of current driver/toolkit package state"
    plan "apt-get purge old nvidia-*/cuda-* packages"
    plan "apt-get install nvidia-driver-${target_branch}-server (or the available flavor for branch ${target_branch})"
    if [[ "$NVSWITCH_PRESENT" == "1" ]]; then
      if [[ "$SKIP_FABRIC_MANAGER" == "1" ]]; then
        plan "SKIP Fabric Manager (--no-fabric-manager) — NVSwitch present, so multi-GPU NVLink will stay DOWN until it is installed separately"
      else
        plan "apt-get install nvidia-fabricmanager-${target_branch}  (NVSwitch detected; must match the driver)"
        plan "systemctl enable nvidia-fabricmanager  (starts on boot with the new driver)"
      fi
    elif [[ "$FABRIC_MANAGER_INSTALLED" == "1" ]]; then
      plan "NOTE: Fabric Manager ${FABRIC_MANAGER_VERSION} is installed but no NVSwitch was detected."
      plan "      The purge above removes it and it will NOT be reinstalled (nothing for it to manage"
      plan "      on a PCIe system). If you want it back to match branch ${target_branch}, install"
      plan "      nvidia-fabricmanager-${target_branch} manually after the reboot."
    fi
    plan "apt-get install cuda-toolkit-${REQUESTED_CUDA_VERSION//./-}  (same run, before reboot — files-only, doesn't need loaded driver)"
    plan "REBOOT REQUIRED after this step; the post-reboot re-run only validates"
    plan "If the install command itself fails (before reboot), auto-restore the snapshot"
    plan "If validation fails AFTER reboot on the next run, that run will detect it and you can roll back manually with --rollback <snapshot>"
    return
  fi

  # Snapshot BEFORE purging anything — this is the only point where a
  # driver rollback is cheap (no reboot needed yet, nothing destructive
  # has happened). Once the new driver is actually loaded after a reboot,
  # "rollback" becomes "reinstall old packages + reboot again" — still
  # supported, just not instant. We say so explicitly below.
  take_snapshot "before: NVIDIA driver upgrade to ${target_branch}"

  # Resolve the concrete package name BEFORE purging anything, so an
  # unresolvable branch aborts while the box is still untouched.
  ensure_cuda_keyring
  local driver_pkg
  if ! driver_pkg="$(resolve_driver_package "$target_branch")"; then
    die "No installable driver package found for branch ${target_branch} (tried nvidia-driver-${target_branch}-server, nvidia-driver-${target_branch}, cuda-drivers-${target_branch}). Nothing was changed."
  fi
  log "Resolved driver branch ${target_branch} -> package: ${driver_pkg}"

  ensure_apt_free
  apt_get purge -y -qq "nvidia-*" "libnvidia-*" "cuda-*" "nvidia-driver-*" "*cudnn*" "*nsight*" 2>/dev/null || true
  apt_get autoremove -y -qq 2>/dev/null || true
  ensure_cuda_keyring

  log "Installing ${driver_pkg} ..."
  if ! apt_get install -y -qq "${driver_pkg}" nvidia-modprobe; then
    fail "Driver installation command failed."
    warn "Rolling back to the previous driver packages (pre-reboot, so this is safe and immediate)..."
    if restore_from_snapshot "$LAST_SNAPSHOT_FILE"; then
      ok "Driver packages restored to their pre-upgrade versions."
      warn "A reboot may still be needed to fully clear the failed install attempt: sudo reboot"
    else
      fail "Automatic rollback of the driver failed. Manual recovery needed."
      fail "Snapshot for reference: $LAST_SNAPSHOT_FILE"
    fi
    die "Driver installation failed and rollback was attempted. See messages above."
  fi
  ok "Driver branch ${target_branch} installed (${driver_pkg})"

  # Install the CUDA toolkit for the requested version RIGHT NOW, in the same
  # run as the driver. The toolkit is a set of files + a /usr/local/cuda
  # symlink — it doesn't need the new driver to be loaded (that only matters
  # for actually RUNNING GPU code), only for the driver packages to be
  # present, which they are as of the line above. Doing it here means the
  # post-reboot re-run is a clean validate-only pass instead of another
  # install cycle.
  #
  # If this fails we still keep the driver install: the snapshot taken at
  # the top covered BOTH driver and any previous toolkit, and _do_install_toolkit
  # itself is small enough that a discrete failure here is fixable on the
  # post-reboot run without dragging the driver install back down with it.
  # Fabric Manager must match the driver and must be in place BEFORE the
  # reboot on NVSwitch boxes, otherwise the fabric comes up dead and
  # multi-GPU NCCL fails after what looks like a successful upgrade.
  local fm_ok=1
  if [[ "$NVSWITCH_PRESENT" == "1" ]]; then
    log "NVSwitch detected — installing matching Fabric Manager for branch ${target_branch}..."
    install_fabric_manager "$target_branch" || fm_ok=0
  elif [[ "$FABRIC_MANAGER_INSTALLED" == "1" ]]; then
    log "Fabric Manager ${FABRIC_MANAGER_VERSION} was installed but no NVSwitch is present — it was removed by the purge and is not being reinstalled."
    log "That is harmless on a PCIe system. To restore it matching branch ${target_branch}: sudo apt-get install nvidia-fabricmanager-${target_branch}"
  else
    log "No NVSwitch detected — Fabric Manager not required on this system."
  fi

  local toolkit_installed=0
  log "Installing CUDA Toolkit ${REQUESTED_CUDA_VERSION} alongside the driver (before reboot)..."
  if _do_install_toolkit; then
    toolkit_installed=1
    ok "CUDA Toolkit ${REQUESTED_CUDA_VERSION} installed. The post-reboot run only needs to validate."
  else
    warn "CUDA Toolkit ${REQUESTED_CUDA_VERSION} install did not complete in this run."
    warn "The driver upgrade to ${target_branch} succeeded and is preserved."
    warn "After the reboot, re-run to finish the toolkit install:"
    warn "    sudo bash $0 --cuda-version ${REQUESTED_CUDA_VERSION}"
  fi

  warn "──────────────────────────────────────────────────────────────"
  if [[ "$NVSWITCH_PRESENT" == "1" && "$fm_ok" != "1" ]]; then
    fail "FABRIC MANAGER WAS NOT INSTALLED on an NVSwitch system."
    warn "After the reboot, nvidia-smi and single-GPU work will look fine, but"
    warn "multi-GPU NVLink collectives (NCCL/P2P) will FAIL until you install"
    warn "nvidia-fabricmanager-${target_branch} and start the service. Resolve this"
    warn "BEFORE running any multi-GPU benchmark on this box."
    warn ""
  fi
  warn "A REBOOT is required to load the new driver: sudo reboot"
  if [[ "$toolkit_installed" == "1" ]]; then
    warn "After reboot, the CUDA Toolkit is already installed — re-running"
    warn "bootstrap.sh will validate everything and continue with the deploy:"
    warn "    ./bootstrap.sh --cuda-version ${REQUESTED_CUDA_VERSION}"
  else
    warn "Then re-run:  sudo ./cuda_setup.sh --cuda-version ${REQUESTED_CUDA_VERSION}"
  fi
  warn ""
  warn "NOTE ON ROLLBACK AFTER REBOOT: if the new driver does not come up"
  warn "cleanly after reboot, you can restore the previous driver with:"
  warn "    sudo ./cuda_setup.sh --rollback ${LAST_SNAPSHOT_FILE}"
  warn "    sudo reboot   (a second reboot is required to load the"
  warn "                   restored driver — this script cannot skip"
  warn "                   that step, it is a kernel-level requirement)"
  warn "──────────────────────────────────────────────────────────────"
  exit 0
}

# ---------------------------------------------------------------------------
# Fabric Manager (HGX / NVSwitch systems only)
# ---------------------------------------------------------------------------
# On NVSwitch systems Fabric Manager MUST match the driver version. A driver
# upgrade that leaves an old Fabric Manager behind brings the NVLink fabric
# down: nvidia-smi still works, single-GPU jobs still work, but multi-GPU
# NCCL/P2P collectives fail — which is exactly the path a multi-GPU vLLM
# benchmark leg depends on. Called from the driver install path (so FM lands
# in the same run as the driver, before the reboot) and again on later runs
# as a version-match check.
install_fabric_manager() {
  local branch="$1"

  if [[ "$SKIP_FABRIC_MANAGER" == "1" ]]; then
    warn "Skipping Fabric Manager (--no-fabric-manager). On an NVSwitch system the NVLink fabric will NOT come up until a matching Fabric Manager is installed and started."
    return 0
  fi

  local fm_pkg="nvidia-fabricmanager-${branch}"
  if ! apt-cache show "$fm_pkg" >/dev/null 2>&1; then
    warn "Fabric Manager package '$fm_pkg' is not available in the configured repos."
    warn "This box has NVSwitch, so multi-GPU NVLink will not work without it."
    warn "Check what IS available with: $0 --probe-versions"
    return 1
  fi

  log "Installing ${fm_pkg} (must match driver branch ${branch})..."
  if ! apt_get install -y -qq "$fm_pkg"; then
    warn "Fabric Manager install failed. Multi-GPU NVLink will not be available until this is resolved."
    return 1
  fi

  # Enable but do NOT start: the new driver isn't loaded until the reboot, so
  # starting FM now would just fail. Enabling means it comes up on boot.
  systemctl enable nvidia-fabricmanager >/dev/null 2>&1 || \
    warn "Could not enable the nvidia-fabricmanager service — enable it manually: sudo systemctl enable --now nvidia-fabricmanager"

  local fm_installed
  fm_installed="$(dpkg -l 2>/dev/null | awk -v p="$fm_pkg" '/^ii/ && $2 == p {print $3; exit}')"
  ok "Fabric Manager installed: ${fm_pkg} ${fm_installed:-}"
  log "It is enabled for boot and will start with the new driver after the reboot."
  return 0
}

# Version-match check for runs where the driver was NOT changed (e.g. a
# toolkit-only upgrade, or a post-reboot validation pass). Reports a mismatch
# loudly rather than silently letting a broken fabric through.
check_fabric_manager_match() {
  [[ "$NVSWITCH_PRESENT" == "1" ]] || return 0
  [[ "$SKIP_FABRIC_MANAGER" == "1" ]] && return 0

  if [[ "$FABRIC_MANAGER_INSTALLED" != "1" ]]; then
    fail "NVSwitch detected but Fabric Manager is not installed — multi-GPU NVLink collectives (NCCL/P2P) will fail."
    warn "Install the version matching driver ${DRIVER_VERSION:-current}: sudo apt-get install nvidia-fabricmanager-${DRIVER_MAJOR:-<branch>}"
    return 1
  fi

  # Compare full driver version against FM version — NVIDIA requires an
  # exact match, not just the same branch.
  local fm_short="${FABRIC_MANAGER_VERSION%%-*}"
  if [[ -n "$DRIVER_VERSION" && -n "$fm_short" && "$fm_short" != "$DRIVER_VERSION"* && "$DRIVER_VERSION" != "$fm_short"* ]]; then
    fail "Fabric Manager (${FABRIC_MANAGER_VERSION}) does not match the driver (${DRIVER_VERSION}). NVIDIA requires these to match exactly."
    warn "Fix with: sudo apt-get install --allow-downgrades nvidia-fabricmanager-${DRIVER_MAJOR}=${DRIVER_VERSION}-1 && sudo systemctl restart nvidia-fabricmanager"
    return 1
  fi

  local fm_state=""
  fm_state="$(systemctl is-active nvidia-fabricmanager 2>/dev/null || true)"
  [[ -n "$fm_state" ]] || fm_state="inactive/absent"
  if [[ "$fm_state" != "active" ]]; then
    fail "Fabric Manager is installed and version-matched but the service is '${fm_state}' — the NVLink fabric is down."
    warn "Start it with: sudo systemctl enable --now nvidia-fabricmanager"
    return 1
  fi

  ok "Fabric Manager ${FABRIC_MANAGER_VERSION} matches driver ${DRIVER_VERSION} and is active"
  return 0
}

# ---------------------------------------------------------------------------
# NVIDIA Container Toolkit
# ---------------------------------------------------------------------------
nvidia_container_toolkit_ready() {
  # Use the same Docker GPU smoke test as the later Phase 1 validation. A
  # package-only check can report false negatives when the runtime is already
  # functioning correctly, which is exactly the behavior we want to avoid.
  if ! have docker; then
    return 1
  fi
  if ! docker info >/dev/null 2>&1; then
    return 1
  fi
  docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi >/dev/null 2>&1
}

action_setup_nct() {
  hr
  log "Checking NVIDIA Container Toolkit (required for Docker GPU benchmarks)"

  if nvidia_container_toolkit_ready; then
    NCT_INSTALLED=1
    ok "NVIDIA Container Toolkit already installed and configured. Skipping."
    return
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    plan "Install nvidia-container-toolkit"
    plan "nvidia-ctk runtime configure --runtime=docker"
    plan "systemctl restart docker"
    return
  fi

  if [[ "$DOCKER_INSTALLED" != "1" ]]; then
    warn "Docker is not installed. Installing Docker Engine first..."
    ensure_apt_free
    curl -fsSL https://get.docker.com | sh
    systemctl enable --now docker
    DOCKER_INSTALLED=1
    ok "Docker installed"
  fi

  log "Installing NVIDIA Container Toolkit..."
  ensure_apt_free
  sudo install -d -m 0755 /usr/share/keyrings /etc/apt/sources.list.d
  if [[ ! -f /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg ]]; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
      gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg 2>/dev/null
  fi
  if [[ ! -f /etc/apt/sources.list.d/nvidia-container-toolkit.list ]]; then
    curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
      sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
      tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  fi
  apt_get update -qq
  apt_get install -y -qq nvidia-container-toolkit

  log "Configuring Docker to use the NVIDIA runtime..."
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker
  NCT_INSTALLED=1
  ok "NVIDIA Container Toolkit installed and configured"
}

# ===========================================================================
# SECTION 9 — VALIDATION
# ===========================================================================
# Lightweight, fast checks used to verify a state RIGHT AFTER an install
# action or a rollback — no Docker pull (slow), just the things that prove
# the driver+toolkit combination is actually functional. Returns 0/1,
# prints nothing on success so it can be used silently inside rollback flow.
validate_core_silent() {
  local cuda_ver="$1"
  have nvidia-smi && nvidia-smi >/dev/null 2>&1 || return 1
  local toolkit_dir="/usr/local/cuda-${cuda_ver}"
  [[ -x "${toolkit_dir}/bin/nvcc" ]] || return 1
  "${toolkit_dir}/bin/nvcc" --version >/dev/null 2>&1 || return 1
  ls "${toolkit_dir}"/lib64/libcudart.so* >/dev/null 2>&1 || return 1
  return 0
}

# Used specifically after an automatic rollback: checks whichever CUDA
# version the snapshot restored us to (read from the live symlink, since
# REQUESTED_CUDA_VERSION may be the version that FAILED, not the restored one).
validate_installation_quiet() {
  local restored_ver
  restored_ver="$(readlink -f /usr/local/cuda 2>/dev/null | grep -oE '[0-9]+\.[0-9]+$' || true)"
  [[ -n "$restored_ver" ]] || return 0   # nothing was active before either — trivially fine
  validate_core_silent "$restored_ver"
}

validate_installation() {
  hr
  log "STEP — Validating installation"

  if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    ok "nvidia-smi responds: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
  else
    fail "nvidia-smi did not respond"
  fi

  local toolkit_dir="/usr/local/cuda-${REQUESTED_CUDA_VERSION}"
  if [[ -x "${toolkit_dir}/bin/nvcc" ]]; then
    ok "nvcc found: $("${toolkit_dir}/bin/nvcc" --version 2>/dev/null | grep -oE 'release [0-9.]+')"
  else
    fail "nvcc not found at ${toolkit_dir}/bin/nvcc"
  fi

  if have docker; then
    ok "Docker present: $(docker --version 2>/dev/null)"
  else
    fail "Docker not found"
  fi

  if nvidia_container_toolkit_ready; then
    ok "NVIDIA Container Toolkit ready for Docker GPU passthrough"
  else
    fail "NVIDIA Container Toolkit is not passing the Docker GPU smoke test"
  fi

  # On HGX/NVSwitch boxes a version-mismatched or stopped Fabric Manager is
  # invisible to every check above but breaks multi-GPU NCCL. Check explicitly.
  check_fabric_manager_match || true

  if have docker; then
    log "Testing Docker GPU passthrough..."
    local image="nvidia/cuda:${REQUESTED_CUDA_VERSION}.0-base-ubuntu22.04"
    if docker run --rm --gpus all "$image" nvidia-smi >/dev/null 2>&1; then
      ok "Docker GPU passthrough verified using $image"
    else
      fail "Docker could not access the GPU using $image. Check: nvidia-ctk runtime configure --runtime=docker && systemctl restart docker"
    fi
  fi
}

# ===========================================================================
# MAIN
# ===========================================================================
main() {
  # Early-exit utility modes — these don't need environment detection
  # against a requested version; they operate on snapshot files directly.
  if [[ "$LIST_SNAPSHOTS" == "1" ]]; then
    list_snapshots
    exit 0
  fi
  if [[ "$PROBE_VERSIONS" == "1" ]]; then
    detect_environment   # populates driver/CUDA/NVSwitch state for the report
    probe_versions
    exit 0
  fi
  if [[ -n "$ROLLBACK_FILE" ]]; then
    detect_environment   # so DRIVER_VERSION etc. are populated for messaging
    if restore_from_snapshot "$ROLLBACK_FILE"; then
      log "Manual rollback complete. Verify with: nvidia-smi && nvcc --version"
      exit 0
    else
      exit 1
    fi
  fi

  hr
  printf '%s%sCogniware GPU Provisioning — CUDA Setup%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  [[ "$CHECK_ONLY" == "1" ]] && printf '  Mode: CHECK-ONLY (no changes will be made)\n'
  [[ "$DRY_RUN" == "1" ]] && printf '  Mode: DRY-RUN (no changes will be made)\n'
  hr

  detect_environment
  ensure_virtualenv

  if [[ "$CHECK_ONLY" == "1" ]]; then
    # In check-only mode we still need a version to evaluate against, but
    # we never silently assume one — if not given, show the menu so the
    # "recommendation" is for a version the user actually cares about.
    resolve_target_version
    decide_action
    print_decision
    log "Check-only mode: stopping here. No changes made."
    exit 0
  fi

  resolve_target_version
  decide_action
  print_decision

  case "$DECISION" in
    SKIP)
      # Already compliant — per the idempotency rule, we make NO package
      # changes at all. We DO still run validation, because "no action
      # needed" should mean "and here's proof it actually works", not
      # just "we didn't check."
      ok "$DECISION_REASON"
      REQUESTED_CUDA_VERSION="${ACTIVE_CUDA_VERSION}"   # validate what's actually there
      ;;
    TOOLKIT_ONLY) action_install_toolkit_only ;;
    NEEDS_DRIVER_CONFIRM)
      if [[ "$DRY_RUN" == "1" ]]; then
        plan "Would prompt for driver upgrade confirmation (or require --allow-driver-upgrade / --align-driver)"
        # Delegate to the real function so the printed plan is the ACTUAL
        # sequence (driver -> Fabric Manager -> toolkit -> reboot), not a
        # hand-maintained summary that can drift from it. Its dry-run branch
        # returns without changing anything.
        action_install_driver
      else
        confirm_driver_upgrade
        action_install_driver   # exits after requesting reboot
      fi
      ;;
  esac

  action_setup_nct

  if [[ "$DRY_RUN" == "1" ]]; then
    log "Dry-run complete. No changes were made."
    print_summary
    exit 0
  fi

  validate_installation
  print_summary

  if [[ "$FAIL" -gt 0 ]]; then
    printf '\n%s%d check(s) failed.%s See [FAIL] lines above.\n\n' "$C_RED" "$FAIL" "$C_RST"
    exit 1
  fi
  printf '\n%s✓ Environment ready: driver %s + CUDA %s + Docker GPU passthrough%s\n\n' "$C_GRN" "$DRIVER_VERSION" "$REQUESTED_CUDA_VERSION" "$C_RST"
}

main "$@"
