#!/usr/bin/env bash
# Copyright (c) 2026 CogniwareAI. All rights reserved.
#
# CogniForge 0.3 — run the gateway against a fleet you already own.
#
#   ./launch.sh                          launch, using ./.env
#   ./launch.sh --env-file prod.env      launch, using another file
#   ./launch.sh --probe-only             check the fleet is reachable; start nothing
#   ./launch.sh --dry-run                render the stack and print it; start nothing
#   ./launch.sh --status                 what is running, and is it healthy
#   ./launch.sh --verify-only            re-run the confidential-posture verification
#   ./launch.sh --env-template           print the annotated .env template
#   ./launch.sh --down                   tear it down
#
# There is no --profile and no --recommend. In 0.3 there is nothing to choose: your .env
# names your endpoints, your key and your model, and that is the whole configuration.
# There is also no GPU, no driver floor, no container toolkit and no model download —
# your inference servers already hold the weights, and CogniForge only speaks HTTP to
# them. NVIDIA and AMD fleets are the same deployment.
#
# REQUIREMENTS: bash, docker with Compose v2, curl. That is the whole list. Everything
# that parses YAML or JSON runs inside the platform image, which carries its own Python.
#
# What it does, in order:
#   1. read and sanity-check the .env
#   2. pull the platform image if it is not present
#   3. probe every fleet endpoint FROM A CONTAINER (auth, /health, /v1/models)
#   4. render a two-file stack: fleet-backends.yaml + docker-compose.cogniforge.yml
#   5. start the gateway (+ redis, if you asked for it) and wait for health
#   6. verify the confidential posture and smoke-test the gateway
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# shellcheck source=/dev/null
[[ -f image.env ]] && source image.env

IMAGE="${CW_IMAGE:-}"
ENV_FILE="$HERE/.env"
GEN_DIR="$HERE/deploy/generated"
COMPOSE_FILE="$GEN_DIR/docker-compose.cogniforge.yml"
PROBE_JSON="$GEN_DIR/fleet-probe.json"

DOWN=0; PROBE_ONLY=0; DRY_RUN=0; VERIFY_ONLY=0; STATUS=0; TEMPLATE=0; PULL=1
NO_SMOKE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-file)     ENV_FILE="${2:?--env-file needs a path}"; shift 2 ;;
    --image)        IMAGE="${2:?}"; shift 2 ;;
    --probe-only)   PROBE_ONLY=1; shift ;;
    --dry-run)      DRY_RUN=1; shift ;;
    --status)       STATUS=1; shift ;;
    --verify-only)  VERIFY_ONLY=1; shift ;;
    --env-template) TEMPLATE=1; shift ;;
    --down)         DOWN=1; shift ;;
    --no-pull)      PULL=0; shift ;;
    --no-smoke)     NO_SMOKE=1; shift ;;
    -h|--help)      sed -n '3,20p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown option: $1  (try --help)" >&2; exit 2 ;;
  esac
done

BOLD=$'\e[1m'; DIM=$'\e[2m'; GRN=$'\e[32m'; YEL=$'\e[33m'; RED=$'\e[31m'; RST=$'\e[0m'
step() { echo; echo "${BOLD}==> $*${RST}"; }
ok()   { echo "  ${GRN}ok${RST}   $*"; }
warn() { echo "  ${YEL}warn${RST} $*"; }
die()  { echo "  ${RED}fail${RST} $*" >&2; exit 1; }

[[ -n "$IMAGE" ]] || die "no platform image configured.
       image.env is missing or empty. Re-extract the bundle from the image, or pass
       --image ghcr.io/<org>/cogniforge-minimal:<tag>."

command -v docker >/dev/null || die "docker not found. Install Docker Engine with Compose v2."

ensure_image() {
  docker image inspect "$IMAGE" >/dev/null 2>&1 && return 0
  [[ "$PULL" -eq 1 ]] || die "$IMAGE is not present locally and --no-pull was given.
       Load it from the offline bundle instead:
         zstd -d < cogniforge-minimal-<version>.tar.zst | docker load"
  step "pulling $IMAGE"
  docker pull "$IMAGE" 2>&1 | sed 's/^/  /' \
    || die "could not pull $IMAGE.
       If this is a private registry, authenticate first:
         docker login ${IMAGE%%/*} -u <user>
       For an air-gapped host, load the offline bundle instead:
         zstd -d < cogniforge-minimal-<version>.tar.zst | docker load"
  ok "pulled $IMAGE"
}

# ─── the image is the interpreter ────────────────────────────────────────────
# Every operation that parses YAML or JSON goes through here, exactly as in 0.1, so the
# host needs no Python. Two things differ from 0.1's helper:
#
#   -e NAME, name only. The configuration reaches this process as its ENVIRONMENT, never
#   as arguments — so the fleet API key stays out of `ps`, out of shell history and out of
#   this launcher's own --dry-run report. Name-only forwarding is what keeps the VALUE off
#   the command line: docker copies it from our environment, where `source` put it.
#
#   Deliberately NOT --env-file: docker's --env-file parser and compose's env_file do not
#   agree about quotes. docker keeps them (CW_BACKEND_API_KEY="sk-x" becomes the 6-character
#   value including quotes); compose and bash strip them. Passing the values bash already
#   normalized means the probe tests the same credential the gateway will present, which is
#   the entire point of probing. FLEET_ENV is also the explicit list of what the image is
#   told — nothing else in the customer's .env is forwarded here.
#
#   --add-host / --network: the probe must see the network the GATEWAY will see. A probe run
#   on the host proves nothing about a container's reachability, and `localhost` is
#   precisely the case where the two disagree. So the probe container gets the same
#   host-gateway alias and the same external fleet network the rendered stack will use.
FLEET_ENV=(CW_FLEET_URLS CW_BACKEND_API_KEY CW_FLEET_MODEL CW_FLEET_MAX_MODEL_LEN
           CW_FLEET_MAX_OUTPUT_TOKENS CW_FLEET_MAX_NUM_SEQS CW_FLEET_MAX_NUM_BATCHED_TOKENS
           CW_FLEET_NETWORK CW_FLEET_HOST_NETWORK
           CW_WITH_REDIS CW_CONTAINER_NAME CW_MOUNT_ENV CW_PROBE_TIMEOUT CW_ENVIRONMENT)

cw() {
  local args=() name
  for name in "${FLEET_ENV[@]}"; do args+=(-e "$name"); done
  args+=(--add-host "host.docker.internal:host-gateway")
  if [[ -n "${CW_FLEET_NETWORK:-}" ]]; then
    args+=(--network "$CW_FLEET_NETWORK")
  elif [[ "${CW_FLEET_HOST_NETWORK:-0}" == "1" ]]; then
    args+=(--network host)
  fi
  docker run --rm -i \
    --user "$(id -u):$(id -g)" \
    "${args[@]}" \
    -v "$HERE:/deploy" \
    --entrypoint /opt/cogniforge/bin/python3 \
    "$IMAGE" /app/bootstrap/cw.py "$@"
}

# cw() with no .env — for the one subcommand that must work before there is one.
cw_bare() {
  docker run --rm -i --user "$(id -u):$(id -g)" \
    --entrypoint /opt/cogniforge/bin/python3 \
    "$IMAGE" /app/bootstrap/cw.py "$@"
}

if [[ "$TEMPLATE" -eq 1 ]]; then ensure_image; cw_bare env-template; exit 0; fi

# ─── the .env, which is the entire configuration ─────────────────────────────
# Read on the host too, not only handed to compose: the launcher needs the port, the
# container name and the network mode to render and to report, and a missing or
# unreadable file must fail here rather than as a compose error with no context.
[[ -f "$ENV_FILE" ]] || die "no configuration file at $ENV_FILE
       Start from the annotated template:
         ./launch.sh --env-template > .env && \$EDITOR .env
       or point at another file with --env-file <path>."
[[ -r "$ENV_FILE" ]] || die "$ENV_FILE is not readable by $(id -un)."

# set -a exports every assignment, which is what compose's env_file does too. Sourcing a
# file the operator owns is no more trust than running this script, but it does mean the
# .env must be a plain KEY=VALUE file: no command substitution, no `export`, no shell.
set -a
# shellcheck source=/dev/null
source "$ENV_FILE"
set +a

ENV_FILE_ABS="$(readlink -f "$ENV_FILE")"
GATEWAY_PORT="${CW_GATEWAY_PORT:-8000}"
CTR="${CW_CONTAINER_NAME:-cogniforge}"
WITH_REDIS="${CW_WITH_REDIS:-0}"

# A .env holding a fleet key should not be world-readable. Advisory: it is the customer's
# file and their call, but a silent 0644 credential is worth one line of output.
PERM="$(stat -c '%a' "$ENV_FILE_ABS" 2>/dev/null || echo '')"
if [[ -n "${CW_BACKEND_API_KEY:-}" ]] && [[ -n "$PERM" ]] && [[ "${PERM: -2}" != "00" ]]; then
  warn "$ENV_FILE is mode $PERM and holds a fleet API key; consider chmod 600"
fi

# ─── informational and teardown modes ────────────────────────────────────────
if [[ "$DOWN" -eq 1 ]]; then
  step "tearing down"
  if [[ -f "$COMPOSE_FILE" ]]; then
    docker compose --env-file "$ENV_FILE_ABS" -f "$COMPOSE_FILE" down --remove-orphans \
      2>&1 | sed 's/^/  /' || true
  else
    # No rendered stack to tear down (a fresh extract, or someone deleted it). Remove by
    # name so a running deployment is not left orphaned by a missing file.
    docker rm -f "$CTR" cognikv-redis 2>/dev/null | sed 's/^/  /' || true
  fi
  ok "down"
  exit 0
fi

if [[ "$STATUS" -eq 1 ]]; then
  step "status"
  if [[ -f "$COMPOSE_FILE" ]]; then
    docker compose --env-file "$ENV_FILE_ABS" -f "$COMPOSE_FILE" ps
  else
    warn "no rendered stack at $COMPOSE_FILE — this deployment has not been launched"
  fi
  state="$(docker inspect -f '{{.State.Health.Status}}' "$CTR" 2>/dev/null || echo absent)"
  echo "  gateway container: $CTR ($state)"
  if [[ "$state" == "healthy" ]]; then
    echo "  ${DIM}$(curl -fsS --max-time 5 "http://localhost:$GATEWAY_PORT/v1/models" \
              2>/dev/null | head -c 200)${RST}"
  fi
  exit 0
fi

ensure_image

if [[ "$VERIFY_ONLY" -eq 1 ]]; then
  exec ./verify/verify_confidential.sh "$IMAGE" "$GATEWAY_PORT"
fi

# ─── 1. preflight: the fleet, not the host ───────────────────────────────────
# This is where 0.1 checked GPUs, VRAM and the driver version. None of that exists here;
# what can go wrong instead is the fleet — wrong address, wrong key, a proxy that does
# not serve /health, a model that is not loaded. All four are cheap to detect and
# expensive to diagnose after the gateway is up and reporting "no usable backends".
step "preflight"
MISSING=()
docker info >/dev/null 2>&1 \
  || MISSING+=("docker daemon not reachable|sudo usermod -aG docker \$USER, then start a new login shell")
docker compose version >/dev/null 2>&1 \
  || MISSING+=("docker compose v2 not available|install the compose plugin")
command -v curl >/dev/null \
  || MISSING+=("curl not found|needed to smoke-test the gateway over HTTP")
[[ -n "${CW_FLEET_URLS:-}" ]] \
  || MISSING+=("CW_FLEET_URLS is not set in $ENV_FILE|list your endpoints, e.g. http://10.0.0.11:8000")

# CW_API_AUTH_KEYS_FILE is a HOST path that the renderer mounts into the container. Both
# checks below are failures the gateway would otherwise report as a crash-loop AFTER `up`:
# a missing file fail-fasts at startup, and one the container's uid cannot read raises a
# PermissionError out of the same loader. A stale path from another machine's .env — the
# common case — is caught here.
AUTH_KEYS_ABS=""
if [[ -n "${CW_API_AUTH_KEYS_FILE:-}" ]]; then
  AUTH_KEYS_ABS="$(readlink -f "$CW_API_AUTH_KEYS_FILE" 2>/dev/null || echo "$CW_API_AUTH_KEYS_FILE")"
  if [[ ! -f "$AUTH_KEYS_ABS" ]]; then
    MISSING+=("CW_API_AUTH_KEYS_FILE does not exist on this host: $AUTH_KEYS_ABS|it is a HOST path, mounted read-only into the container. If this .env came from another machine, clear it and set CW_API_AUTH_KEYS inline instead")
  else
    read -r _uid _gid _mode < <(stat -c '%u %g %a' "$AUTH_KEYS_ABS")
    # The gateway runs as 65532:65532. Match the bit that uid would actually use.
    if ! { [[ "$_uid" == 65532 && $((0$_mode & 0400)) -ne 0 ]] \
        || [[ "$_gid" == 65532 && $((0$_mode & 0040)) -ne 0 ]] \
        || [[ $((0$_mode & 0004)) -ne 0 ]]; }; then
      MISSING+=("CW_API_AUTH_KEYS_FILE is not readable by the gateway's uid 65532 (mode $_mode, owner $_uid:$_gid)|sudo chown $(id -un):65532 $AUTH_KEYS_ABS && chmod 640 $AUTH_KEYS_ABS  — you keep read/write, the container reads it as group 65532, nobody else can read it at all")
    fi
  fi
fi
if [[ "${#MISSING[@]}" -gt 0 ]]; then
  echo
  for m in "${MISSING[@]}"; do
    echo "  ${RED}missing${RST} ${m%%|*}"
    echo "          ${DIM}${m#*|}${RST}"
  done
  echo
  die "${#MISSING[@]} prerequisite(s) missing. Nothing was started."
fi
ok "docker + compose v2 + curl"

# An existing container of this name from ANOTHER stack (a 0.1 deployment, most likely)
# would make `up` fail with "name is already in use" and nothing else. Every CogniForge
# release names its gateway `cogniforge` and wants :8000, so two of them on one host is a
# real collision, and it is worth naming.
EXISTING_PROJECT="$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' \
                    "$CTR" 2>/dev/null || echo '')"
if [[ -n "$EXISTING_PROJECT" ]] && [[ "$EXISTING_PROJECT" != "cogniforge-minimal" ]]; then
  die "a container named '$CTR' already belongs to the compose project
       '$EXISTING_PROJECT' — most likely an earlier CogniForge deployment on this host.
       Two of them cannot both own that name (or port $GATEWAY_PORT). Stop the other, or
       set CW_CONTAINER_NAME and CW_GATEWAY_PORT in $ENV_FILE."
fi

if [[ -n "${CW_FLEET_NETWORK:-}" ]]; then
  docker network inspect "$CW_FLEET_NETWORK" >/dev/null 2>&1 \
    || die "CW_FLEET_NETWORK='$CW_FLEET_NETWORK' does not exist on this host.
       It must be your fleet's existing network — this launcher never creates it, because
       an empty network would resolve none of your service names. List them:
         docker network ls"
  ok "fleet network: $CW_FLEET_NETWORK (external, joined)"
fi

step "probing the fleet"
echo "  ${DIM}from inside a container, which is where the gateway will run${RST}"
mkdir -p "$GEN_DIR"
if ! cw probe --out /deploy/deploy/generated/fleet-probe.json; then
  echo
  die "one or more endpoints failed preflight. Nothing was started.
       A rejected credential means CW_BACKEND_API_KEY does not match the endpoint's
       --api-key. An unreachable endpoint reached as host.docker.internal means the fleet
       is on this host but not published on that address; a fleet in its own compose
       project needs CW_FLEET_NETWORK set to its network. A non-200 from /health or a
       404 from /v1/models means the URL does not point at a vLLM OpenAI server: wrong
       port, a proxy in front of the fleet, or an engine started with the legacy
       api_server entrypoint instead of \`vllm serve\`.
       Full probe result: $PROBE_JSON"
fi
ok "every endpoint answers /health and advertises a model"

if [[ "$PROBE_ONLY" -eq 1 ]]; then
  step "probe only: nothing started"
  echo "  ${DIM}result written to $PROBE_JSON${RST}"
  exit 0
fi

# ─── 2. render ───────────────────────────────────────────────────────────────
# Two files, both regenerated on every launch so a hand-edit cannot survive unnoticed and
# a changed .env always takes effect. The env file is passed as its HOST path because
# compose is what resolves it, on the host.
step "rendering the deployment"
cw render \
  --out-dir /deploy/deploy/generated \
  --gateway-image "$IMAGE" \
  --gateway-port "$GATEWAY_PORT" \
  --env-file "$ENV_FILE_ABS" \
  --auth-keys-file "$AUTH_KEYS_ABS" \
  --probe-json /deploy/deploy/generated/fleet-probe.json \
  | sed 's/^/  /'
[[ -f "$COMPOSE_FILE" ]] || die "render produced no compose file at $COMPOSE_FILE"
ok "rendered $COMPOSE_FILE"

if [[ "$DRY_RUN" -eq 1 ]]; then
  step "dry run: the resolved stack"
  # `config` makes compose resolve the file the same way `up` would, so this also
  # validates it. Note it prints the resolved environment, including the fleet key.
  docker compose --env-file "$ENV_FILE_ABS" -f "$COMPOSE_FILE" config
  ok "nothing started"
  exit 0
fi

# ─── 3. up ───────────────────────────────────────────────────────────────────
if [[ "$WITH_REDIS" == "1" ]]; then
  step "starting the gateway + CogniKV registry"
else
  step "starting the gateway"
  echo "  ${DIM}no engine containers: the fleet is yours and is already running${RST}"
fi
# A container left behind by a failed `up` — a port that was already bound is the usual
# cause — stays in `Created` state. Compose then STARTS it on the next launch instead of
# recreating it, and it comes up publishing NOTHING: its own health check runs inside the
# container and passes, so the launcher reports a healthy gateway that no client on this
# host can reach. Remove it first. The deployment holds no state (both files are rendered
# fresh above), so there is nothing to preserve. Only ours: a container of this name from
# another project already failed preflight.
STALE_STATE="$(docker inspect -f '{{.State.Status}}' "$CTR" 2>/dev/null || echo '')"
if [[ -n "$STALE_STATE" ]] && [[ "$STALE_STATE" != "running" ]] \
   && [[ "$EXISTING_PROJECT" == "cogniforge-minimal" ]]; then
  docker rm -f "$CTR" >/dev/null 2>&1 \
    && ok "removed a stale '$CTR' ($STALE_STATE) left by an earlier launch"
fi

docker compose --env-file "$ENV_FILE_ABS" -f "$COMPOSE_FILE" up -d
docker compose --env-file "$ENV_FILE_ABS" -f "$COMPOSE_FILE" ps

# Publishing can still fail quietly — the failure mode above is one route to it, not the
# only one. Check the mapping actually exists rather than discovering it as four
# unexplained "no response" lines in the smoke test a minute from now. Host networking
# publishes nothing by design, so the check does not apply there.
if [[ "${CW_FLEET_HOST_NETWORK:-0}" != "1" ]] && [[ -z "$(docker port "$CTR" 2>/dev/null)" ]]; then
  die "the gateway started but published no port on this host, so nothing can reach it —
       not your clients, and not the smoke test below. Its own health check runs INSIDE
       the container and will still report healthy, which is why this is worth stopping
       for. Recreate it:
         docker rm -f $CTR && ./launch.sh"
fi

step "waiting for the gateway"
# Minutes, not the 30 of 0.1: there are no 70B checkpoints to load. What can still take
# time is the gateway's own startup warmup, which sends real completions to every backend
# (CW_API_WARMUP_ENABLED), so the ceiling tracks CW_API_WARMUP_TIMEOUT_MS with headroom.
DEADLINE=$(( SECONDS + 300 ))
while (( SECONDS < DEADLINE )); do
  state="$(docker inspect -f '{{.State.Health.Status}}' "$CTR" 2>/dev/null || echo absent)"
  if [[ "$state" == "healthy" ]]; then echo; ok "gateway healthy"; break; fi
  restarts="$(docker inspect -f '{{.RestartCount}}' "$CTR" 2>/dev/null || echo 0)"
  if [[ "${restarts:-0}" -ge 3 ]]; then
    echo
    warn "gateway restarted ${restarts} times: crash-looping, not starting slowly"
    echo "  ---- last 25 log lines ----"
    docker logs --tail 25 "$CTR" 2>&1 | sed 's/^/  /'
    echo "  ---------------------------"
    die "gateway crash-loop. Your fleet is untouched, so a retry costs nothing."
  fi
  printf "\r  %sgateway: %s   (%ss)   %s" "${DIM}" "$state" "$SECONDS" "${RST}"
  sleep 5
done
[[ "$(docker inspect -f '{{.State.Health.Status}}' "$CTR" 2>/dev/null)" == "healthy" ]] \
  || die "gateway did not become healthy in 5 minutes; check: docker logs $CTR"

# A backend set that failed to load leaves the gateway HEALTHY but serving from the mock
# scaffold — /health is liveness, not correctness. The log line is the only signal, so
# look for it rather than letting a fabricated completion pass the smoke test.
#
# Read the log into a variable first. `docker logs | grep -q` under `set -o pipefail` is a
# race: grep exits at the first match, docker logs takes SIGPIPE, the pipeline reports 141
# and this `if` reads FALSE even when the mock line IS present. The fallback is logged at
# startup — the earliest possible match, so the worst case for the race — which would make
# this guard silently pass a deployment serving fabricated completions. Fail toward noticing.
if grep -q "gateway_backend_mock" <<<"$(docker logs "$CTR" 2>&1 || true)"; then
  warn "the gateway fell back to its MOCK backend: your topology did not load."
  warn "completions would be fabricated. Check: docker logs $CTR | grep backends_config"
  die "refusing to report a working deployment"
fi

# ─── 4. verify ───────────────────────────────────────────────────────────────
# The served model name the smoke test will ask for: what the customer declared, else
# what the probe discovered. Resolved by the image (it owns both the .env contract and the
# probe format) so the host needs no jq and the rule lives in one place.
MODEL_SERVED="$(cw model --probe-json /deploy/deploy/generated/fleet-probe.json \
                | tr -d '\r')"

CW_IMAGE="$IMAGE" ./verify/verify_confidential.sh "$IMAGE" "$GATEWAY_PORT"
if [[ "$NO_SMOKE" -eq 0 ]]; then
  # CW_API_AUTH_KEYS is the one setting that CANNOT be written unquoted: it is JSON, and
  # JSON object keys require double quotes. `source` above therefore applied bash quote
  # removal to it, leaving this shell holding {key:{tenant:default}} — not valid JSON.
  # Compose's env_file parser does no such thing, so the GATEWAY has the real value and
  # only our copy is mangled. Re-read the raw line so the smoke test presents a credential
  # that actually authenticates, instead of reporting 401s against a correct deployment.
  # Matches CW_API_AUTH_KEYS= only; CW_API_AUTH_KEYS_FILE= has _FILE before the '='.
  SMOKE_KEYS="$(sed -n 's/^[[:space:]]*CW_API_AUTH_KEYS=//p' "$ENV_FILE_ABS" | head -1)"
  # With CW_API_AUTH_KEYS_FILE there is no inline JSON to read, so take the same document
  # the gateway was given — it is keyed by the raw key, which is what the smoke test needs.
  # Only when we can read it: the file is often owned by uid 65532 and mode 600, which is
  # the recommended posture and leaves the operator unable to read it. That is not an
  # error, so say what to set rather than failing a working deployment.
  if [[ -z "$SMOKE_KEYS" ]] && [[ -n "$AUTH_KEYS_ABS" ]]; then
    if [[ -r "$AUTH_KEYS_ABS" ]]; then
      SMOKE_KEYS="$(cat "$AUTH_KEYS_ABS")"
    elif [[ -z "${CW_SMOKE_CLIENT_KEY:-}" ]]; then
      warn "$AUTH_KEYS_ABS is not readable by $(id -un), so the smoke test has no client
       key to present and will report 401s. The gateway is fine — it reads the file as
       uid 65532. Set CW_SMOKE_CLIENT_KEY=<one of the keys> to exercise auth."
    fi
  fi
  CW_IMAGE="$IMAGE" CW_API_AUTH_KEYS="${SMOKE_KEYS:-${CW_API_AUTH_KEYS:-}}" \
    ./verify/smoke_gateway.sh "$GATEWAY_PORT" "$MODEL_SERVED" "$CTR" "$IMAGE"
else
  warn "skipping the smoke test (--no-smoke): no completion was sent to your fleet"
fi

step "CogniForge is up"
AUTH_NOTE=""
[[ "${CW_API_REQUIRE_AUTH:-true}" != "false" ]] \
  && AUTH_NOTE=" -H 'Authorization: Bearer <your-client-key>'"
cat <<EOF
  gateway     http://localhost:$GATEWAY_PORT
  fleet       ${CW_FLEET_URLS}
  model       ${MODEL_SERVED:-<discovered at startup>}
  health      curl -s http://localhost:$GATEWAY_PORT/health
  models      curl -s http://localhost:$GATEWAY_PORT/v1/models$AUTH_NOTE
  chat        curl -s http://localhost:$GATEWAY_PORT/v1/chat/completions$AUTH_NOTE \\
                -H 'Content-Type: application/json' \\
                -d '{"model":"$MODEL_SERVED","messages":[{"role":"user","content":"hello"}],"max_tokens":32}'
  config      $ENV_FILE_ABS
  logs        docker logs -f $CTR
  teardown    ./launch.sh --down
EOF
