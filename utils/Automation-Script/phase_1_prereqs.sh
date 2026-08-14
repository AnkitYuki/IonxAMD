#!/usr/bin/env bash
# phase_1_prereqs.sh — Phase 1: validate host prerequisites, prompting to install if missing
# Run standalone:  ./phase_1_prereqs.sh
# Run in dry-run:  DRY_RUN=1 ./phase_1_prereqs.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"


_install_docker() {
  log "Installing Docker Engine from the official Docker apt repository..."
  sudo apt-get update -qq
  sudo apt-get install -y ca-certificates curl gnupg
  sudo install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
    | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/docker.gpg
  sudo chmod a+r /etc/apt/keyrings/docker.gpg
  # shellcheck disable=SC1091
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
https://download.docker.com/linux/ubuntu \
$(. /etc/os-release && echo "${VERSION_CODENAME}") stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
  sudo apt-get update -qq
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io \
    docker-buildx-plugin docker-compose-plugin
  ok "Docker Engine installed"
}

_upgrade_docker() {
  log "Upgrading Docker Engine..."
  # Add the official Docker apt repo if it was not installed from there
  if [[ ! -f /etc/apt/sources.list.d/docker.list ]]; then
    log "Docker apt repo not found — adding it before upgrading..."
    sudo apt-get update -qq
    sudo apt-get install -y ca-certificates curl gnupg
    sudo install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
      | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/docker.gpg
    sudo chmod a+r /etc/apt/keyrings/docker.gpg
    # shellcheck disable=SC1091
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
https://download.docker.com/linux/ubuntu \
$(. /etc/os-release && echo "${VERSION_CODENAME}") stable" \
      | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
  fi
  sudo apt-get update -qq
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io \
    docker-buildx-plugin docker-compose-plugin
  ok "Docker Engine upgraded"
}

_install_compose() {
  log "Installing Docker Compose plugin..."
  sudo apt-get update -qq
  sudo apt-get install -y docker-compose-plugin
  ok "Docker Compose plugin installed"
}

_upgrade_compose() {
  log "Upgrading Docker Compose plugin..."
  sudo apt-get update -qq
  sudo apt-get install -y docker-compose-plugin
  ok "Docker Compose plugin upgraded"
}

_nvidia_container_toolkit_ready() {
  # Treat the real Docker GPU smoke test as the source of truth. This is the
  # same end-to-end signal used later in the vLLM bring-up path, so a package
  # check alone cannot produce false failures.
  if ! have docker; then
    return 1
  fi
  if ! docker info >/dev/null 2>&1; then
    return 1
  fi
  docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi >/dev/null 2>&1
}

_install_nvidia_ct() {
  if _nvidia_container_toolkit_ready; then
    ok "NVIDIA Container Toolkit already installed and configured. Skipping."
    return 0
  fi

  log "Installing NVIDIA Container Toolkit..."
  sudo install -d -m 0755 /usr/share/keyrings /etc/apt/sources.list.d
  if [[ ! -f /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg ]]; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | sudo gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  fi
  if [[ ! -f /etc/apt/sources.list.d/nvidia-container-toolkit.list ]]; then
    curl -sL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null
  fi
  sudo apt-get update -qq
  sudo apt-get install -y nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
  ok "NVIDIA Container Toolkit installed; Docker daemon restarted"
}

_install_curl() {
  log "Installing curl..."
  sudo apt-get update -qq && sudo apt-get install -y curl
  ok "curl installed"
}

# Verify Docker can actually pull AND unpack an image (not just that it is
# installed). On some freshly-provisioned cloud VMs the containerd storage
# backend comes up wedged — pulls succeed but unpacking fails with a
# "metadata.db: no such file or directory" snapshotter error. Restarting
# containerd (then docker) clears it. This function tries the pull, and on
# failure attempts that recovery once before giving up.
_docker_can_pull() {
  docker run --rm hello-world >/dev/null 2>&1
}
_docker_gpu_passthrough() {
  docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi >/dev/null 2>&1
}
_recover_docker_storage() {
  warn "Docker cannot unpack images (containerd storage backend looks wedged). Attempting recovery..."
  if [[ ! -t 0 ]]; then
    log "Non-interactive run — attempting containerd/docker restart automatically."
  fi
  sudo systemctl restart containerd 2>/dev/null || true
  sudo systemctl restart docker 2>/dev/null || true
  sleep 5
}

phase_a_prereqs() {
  hr; log "Phase 1: validating prerequisites"

  # 1. NVIDIA driver — never auto-install; too hardware-specific
  have nvidia-smi || die "nvidia-smi not found. NVIDIA driver missing/broken — ask your infra admin.
        Ref: https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/"
  nvidia-smi >/dev/null 2>&1 || die "nvidia-smi present but failing. Driver is broken — ask your infra admin."
  ok "NVIDIA driver responds"

  # 2. CUDA toolkit (warn-only: container ships its own CUDA)
  if have nvcc; then
    ok "CUDA toolkit: $(nvcc --version | awk '/release/{print $5,$6}' | tr -d ',')"
  else
    warn "nvcc not found. The container image carries CUDA, so this is usually fine, but the guide lists it as a prereq."
  fi

  # 3. Docker Engine + version floor
  if ! have docker; then
    _prompt_and_install "Docker Engine >= ${MIN_DOCKER_MAJOR}.0" _install_docker
  fi
  if have docker; then
    local dver dmaj
    dver="$(docker version --format '{{.Server.Version}}' 2>/dev/null || docker --version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
    dmaj="${dver%%.*}"
    if [[ -n "$dmaj" && "$dmaj" =~ ^[0-9]+$ && "$dmaj" -lt "$MIN_DOCKER_MAJOR" ]]; then
      _prompt_and_install "Docker Engine >= ${MIN_DOCKER_MAJOR}.0 (found $dver)" _upgrade_docker "Upgrade"
      if [[ "$DRY_RUN" != "1" ]]; then
        dver="$(docker version --format '{{.Server.Version}}' 2>/dev/null || docker --version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
      fi
    fi
    ok "Docker Engine: ${dver:-unknown}"
  fi

  # 4. Current user in docker group
  local me; me="${USER:-$(id -un)}"
  if [[ "$(id -u)" -eq 0 ]]; then
    ok "Running as root — docker group not required"
  elif id -nG "$me" 2>/dev/null | tr ' ' '\n' | grep -qx docker; then
    ok "User '$me' is in the docker group"
  elif [[ "$DRY_RUN" == "1" ]]; then
    would "sudo usermod -aG docker $me  (then warn about re-login)"
  elif [[ "${ASSUME_YES:-0}" == "1" || "${YES:-0}" == "1" ]]; then
    sudo usermod -aG docker "$me"
    warn "Added '$me' to the docker group. Log out and back in for it to take effect."
  elif [[ -t 0 ]]; then
    read -rp "    User '$me' is NOT in the docker group. Add now? [y/N]: " yn
    if [[ "$yn" =~ ^[Yy]$ ]]; then
      sudo usermod -aG docker "$me"
      warn "Added '$me' to the docker group. You must log out and back in for it to take effect."
    else
      warn "Skipped. Docker commands may require sudo until '$me' is in the docker group."
    fi
  else
    warn "User '$me' is NOT in the docker group. Run: sudo usermod -aG docker \$USER  (then re-login)"
  fi

  # 5. Docker Compose plugin + version floor
  if ! docker compose version >/dev/null 2>&1; then
    _prompt_and_install "Docker Compose plugin >= ${MIN_COMPOSE_MAJOR}.${MIN_COMPOSE_MINOR}" _install_compose
  fi
  if docker compose version >/dev/null 2>&1; then
    local cver cmaj cmin
    cver="$(docker compose version --short 2>/dev/null | grep -oE '[0-9]+\.[0-9]+' | head -1)"
    cmaj="${cver%%.*}"; cmin="${cver##*.}"
    if [[ -n "$cmaj" && "$cmaj" =~ ^[0-9]+$ ]]; then
      if (( cmaj < MIN_COMPOSE_MAJOR )) || { (( cmaj == MIN_COMPOSE_MAJOR )) && (( cmin < MIN_COMPOSE_MINOR )); }; then
        _prompt_and_install "Docker Compose >= ${MIN_COMPOSE_MAJOR}.${MIN_COMPOSE_MINOR} (found $cver)" _upgrade_compose "Upgrade"
        if [[ "$DRY_RUN" != "1" ]]; then
          cver="$(docker compose version --short 2>/dev/null | grep -oE '[0-9]+\.[0-9]+' | head -1)"
        fi
      fi
    fi
    ok "Docker Compose: ${cver:-unknown}"
  fi

  # 6. NVIDIA Container Toolkit
  if _nvidia_container_toolkit_ready; then
    ok "NVIDIA Container Toolkit already installed and configured. Skipping."
  elif [[ "$DRY_RUN" == "1" ]]; then
    would "verify NVIDIA Container Toolkit via Docker GPU passthrough"
  else
    _prompt_and_install "NVIDIA Container Toolkit" _install_nvidia_ct
    # Re-check after install (skip in dry-run — docker may not be present)
    if [[ "$DRY_RUN" != "1" ]] && ! _nvidia_container_toolkit_ready; then
      warn "NVIDIA Container Toolkit is still not passing the Docker GPU smoke test; the next step will reconfigure Docker runtime."
    fi
  fi
  ok "NVIDIA Container Toolkit check complete"

  # 7. curl (needed by later phases)
  if ! have curl; then
    _prompt_and_install "curl" _install_curl
  fi
  ok "curl available"

  # 8. Docker can actually pull AND unpack an image (catches a wedged
  #    containerd storage backend before the long vLLM image/model deploy).
  if [[ "$DRY_RUN" == "1" ]]; then
    would "verify Docker can pull/unpack (docker run --rm hello-world), with containerd-restart recovery on failure"
  else
    if _docker_can_pull; then
      ok "Docker can pull and unpack images"
    else
      _recover_docker_storage
      if _docker_can_pull; then
        ok "Docker can pull and unpack images (after restarting containerd/docker)"
      else
        die "Docker cannot unpack images even after restarting containerd and docker.
        This is a host-level storage problem, not a vLLM issue. Check:
          docker info | grep -i 'root\|storage'
          journalctl -u docker --no-pager -n 50
        and escalate to whoever provisions the instance."
      fi
    fi
  fi

  # 9. Docker GPU passthrough. This is stricter than "docker info contains
  #    nvidia": vLLM needs libcuda.so.1 and the GPU devices mounted inside
  #    the container, and this catches that before model startup.
  if [[ "$DRY_RUN" == "1" ]]; then
    would "verify Docker GPU passthrough (docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi)"
  else
    if _docker_gpu_passthrough; then
      ok "Docker GPU passthrough works"
    else
      warn "Docker GPU passthrough failed. Reconfiguring NVIDIA Container Toolkit runtime..."
      sudo nvidia-ctk runtime configure --runtime=docker
      sudo systemctl restart docker
      sleep 5
      if _docker_gpu_passthrough; then
        ok "Docker GPU passthrough works after Docker runtime reconfigure"
      else
        die "Docker still cannot expose GPUs to containers.
        This will make vLLM fail with errors like missing libcuda.so.1.
        Check:
          docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi
          docker info | grep -i nvidia
          journalctl -u docker --no-pager -n 80"
      fi
    fi
  fi

  ok "Prerequisites validated"
}

# Run directly when executed as a script (not when sourced by bootstrap.sh)
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  phase_a_prereqs
fi

