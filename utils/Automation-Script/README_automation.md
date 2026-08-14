# Cogniware GPU Bootstrap

This script sets up and validates the **CUDA and GPU runtime environment** on a
server — getting a freshly-rented GPU box ready to run containerized GPU
workloads. Once the environment is ready, it can **optionally deploy any system**
you plug in as a deploy target.

> Two stages: **(1) set up and validate the environment** (always), then
> **(2) optionally deploy a system** of your choice. By default it does only
> stage 1 and stops, so you decide what (if anything) to deploy.

---

## Where to run it

Run it **on the GPU server itself** (the rented box), over SSH — not on your
laptop. Put all the script files together in `~/Automation-Script` on the server.

From your machine, copy the folder up to the server, then SSH in:

```bash
# 1) copy the script folder to the server (run from your machine)
scp -r Automation-Script root@<server-ip>:/root/

# 2) log in to the server
ssh root@<server-ip>

# 3) go to the folder
cd ~/Automation-Script
```

Replace `<server-ip>` with your box's address. Everything after this runs on the server.

---

## What it sets up (the environment)

- **CUDA** — ensures a working CUDA toolkit is present (runs `cuda_setup_v2.sh`;
  driver upgrades are disabled so it never reboots mid-run).
- **Host prerequisites** — validates / installs the NVIDIA driver check, Docker,
  Docker Compose, the NVIDIA Container Toolkit, and `curl`, then confirms Docker
  can actually pull **and unpack** an image.

This stage is **hands-free** — it auto-installs whatever is missing and never
stops for a keypress. When it finishes, the box is validated and ready to run
containerized GPU workloads.

---

## How to run it

```bash
# Set up and validate the environment only (the default)
bash bootstrap.sh

# Set up the environment, then deploy a system
bash bootstrap.sh --deploy <target>

# Preview everything without changing anything
bash bootstrap.sh --deploy <target> --dry-run

# Fully unattended, including the deploy confirmations
bash bootstrap.sh --deploy <target> --yes
```

> **The environment setup never prompts.** A bare `bash bootstrap.sh` runs
> CUDA + prerequisites start-to-finish untouched. Only the optional deploy
> stage pauses between steps (skip those with `--yes`).

---

## Deploying a system (deploy targets)

The deploy stage is generic. A **deploy target** is any system you wire up as a
`deploy_<name>` function inside `bootstrap.sh`. To deploy your system:

- Add a `deploy_<name>` function that acquires, configures, starts, and verifies
  your system.
- Run `bash bootstrap.sh --deploy <name>`.

The environment setup stage is shared and needs no changes — every target reuses
the same validated base. An example target named `helios` is included to show
the pattern; copy it as a starting point for your own, or remove it.

If you pass a target that isn't defined, the script stops immediately and lists
the targets that are available.

---

## Requirements

- A Linux GPU host (Ubuntu; NVIDIA H100/H200) with SSH access.
- `sudo`/root on the box (installs system packages, manages Docker).
- `cuda_setup_v2.sh` present in the same folder as `bootstrap.sh`.
- Anything a specific deploy target needs is defined by that target (e.g.
  credentials, a package source).

---

## Files (keep together in `~/Automation-Script`)

| File | Purpose |
|------|---------|
| `bootstrap.sh` | Main script. Sets up & validates the environment, then optionally runs a deploy target. |
| `common.sh` | Shared config defaults + logging (used by every step). |
| `cuda_setup_v2.sh` | CUDA toolkit setup. |
| `phase_1_prereqs.sh` | Host prerequisite checks/installs (the setup stage). |
| `phase_2_acquire.sh` … `phase_6_verify.sh` | Steps used by the included example deploy target. |

---

## Flags

| Flag | Effect |
|------|--------|
| *(none)* | Set up & validate the environment; on a TTY, then offer an interactive menu of next steps (vLLM / AWS / quality / performance). Unattended runs stop after setup. |
| `--deploy vllm` | After setup, bring up the vLLM application. |
| `--aws` | After setup, run AWS setup / SSM registration (`aws_setup.sh`). |
| `--quality` | After setup, run the EvalQ quality harness (`quality-harness/`). |
| `--perf` | After setup, run the AIPerf performance harness (`performance-harness/`). |
| `--dry-run` | Show what would happen, change nothing. |
| `--yes` | Skip the confirmation prompts (unattended; also skips the menu). |
| `--help` | Full usage. |

### Useful env-var overrides

```bash
DRY_RUN=1              # same as --dry-run
CUDA_SETUP_SCRIPT=…    # path to cuda_setup_v2.sh (default: next to bootstrap.sh)

# Deploy targets may define their own env vars. The included 'helios' example uses:
HF_TOKEN=hf_xxx        # model token (needed for unattended deploy)
CONFIG=8xH200          # force a GPU config instead of auto-detecting
HELIOS_DIR=~/helios    # where its package lives / installs
PACKAGE_ZIP / PACKAGE_URL / REPO_URL   # how it acquires its package
```

---

## Notes

- **The environment setup is workload-agnostic.** Nothing in the CUDA/prereq
  stage is tied to any particular system; it prepares the box for any
  containerized GPU workload.
- **Targets are pluggable.** Adding a system means adding a `deploy_<name>`
  function; the setup stage is shared and unchanged.
- **Package delivery (per target):** for a hands-off deploy, have the target
  fetch its package from a URL or repo rather than requiring a file to be placed
  on the box by hand.
- `cuda_setup_v2.sh` currently targets Ubuntu 22.04 and warns on 24.04 — verify
  package/repo paths if running on 24.04.
Displaying README (3).md.
