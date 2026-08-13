#!/usr/bin/env bash
# Copyright (c) 2026 CogniwareAI. All rights reserved.
#
# End-to-end smoke test for the 0.3 deployment: proves the gateway is alive, that it sees
# the customer's fleet, and that a real completion flows through the COMPILED routing path
# to their endpoints and back.
#
#   verify/smoke_gateway.sh <gateway-port> <served-model> [container] [image]
#
# Differs from 0.1's smoke_fleet.sh in what it may assume. 0.1 owned the fleet, so it
# could count `vllm-*` containers and grep their logs to prove routing spread. Here the
# fleet is the customer's: it may be on other hosts, in another orchestrator, or behind a
# load balancer. So fleet visibility is asserted through the GATEWAY's own view, and
# nothing reaches for a container that is not ours.
#
# The model name is passed IN rather than read from a config: the host has no YAML parser
# and, in 0.3, may not have declared a model at all — launch.sh resolves it (declared,
# else discovered) and hands it over.
set -uo pipefail

PORT="${1:-8000}"
MODEL="${2:-}"
CTR="${3:-cogniforge}"
IMAGE="${4:-${CW_IMAGE:-cogniforge-minimal:latest}}"
BASE="http://localhost:$PORT"

BOLD=$'\e[1m'; DIM=$'\e[2m'; GRN=$'\e[32m'; YEL=$'\e[33m'; RED=$'\e[31m'; RST=$'\e[0m'
pass=0; fail=0
ok()  { echo "  ${GRN}PASS${RST}  $*"; pass=$((pass+1)); }
bad() { echo "  ${RED}FAIL${RST}  $*"; fail=$((fail+1)); }
inf() { echo "  ${YEL}NOTE${RST}  $*"; }

# Client-facing auth is the customer's choice in 0.3 and defaults to ENABLED, so every
# request here carries a credential when one is configured. Without this the whole smoke
# test would fail with 401s against a correctly-configured gateway.
#
# CW_API_AUTH_KEYS is inline JSON keyed by the RAW key; the first key is enough to
# authenticate. Parsed by the image's interpreter, not by jq.
AUTH=()
if [[ "${CW_API_REQUIRE_AUTH:-true}" != "false" ]]; then
  CLIENT_KEY="${CW_SMOKE_CLIENT_KEY:-}"
  CLIENT_TENANT=""
  # Take the TENANT from the same entry as the key. The gateway derives the tenant from
  # the verified key, and api_auth_tenant_cross_check (on by default) rejects a client
  # that also sends a DIFFERENT X-Tenant-ID — so a key bound to any tenant other than
  # "default" would fail here with TENANT_MISMATCH against a perfectly good deployment.
  if [[ -z "$CLIENT_KEY" ]] && [[ -n "${CW_API_AUTH_KEYS:-}" ]]; then
    read -r CLIENT_KEY CLIENT_TENANT < <(
      docker run --rm -i --entrypoint /opt/cogniforge/bin/python3 "$IMAGE" -c \
      'import json,sys
try: d = json.loads(sys.stdin.read())
except Exception: d = {}
k = next(iter(d), "")
meta = d.get(k) if isinstance(d.get(k), dict) else {}
print(k, meta.get("tenant", ""))' <<<"${CW_API_AUTH_KEYS}" 2>/dev/null | tr -d '\r')
  fi
  if [[ -n "$CLIENT_KEY" ]]; then
    AUTH=(-H "Authorization: Bearer $CLIENT_KEY" -H "X-API-Key: $CLIENT_KEY"
          -H "X-Tenant-ID: ${CW_SMOKE_TENANT:-${CLIENT_TENANT:-default}}")
  else
    inf "auth is enabled but no client key was found (CW_API_AUTH_KEYS /"
    inf "    CW_SMOKE_CLIENT_KEY); expect 401s below rather than a broken gateway"
  fi
fi

# JSON parsing runs on the PLATFORM IMAGE's interpreter, not the host's — the host is not
# required to have Python at all. The gateway container is already up, so exec into it; a
# docker run would pay container-creation cost per call for the same interpreter.
pyj() {
  docker exec -i "$CTR" /opt/cogniforge/bin/python3 -c "$1" 2>/dev/null \
    || docker run --rm -i --entrypoint /opt/cogniforge/bin/python3 "$IMAGE" -c "$1" 2>/dev/null
}

echo; echo "${BOLD}==> smoke testing the deployment${RST}"
echo "  ${DIM}gateway $BASE · model ${MODEL:-<none declared>} · container $CTR${RST}"

echo
echo "${BOLD}1. gateway liveness${RST}"
H=$(curl -fsS --max-time 10 "$BASE/health" 2>/dev/null || echo "")
if grep -q '"status"[[:space:]]*:[[:space:]]*"alive"' <<<"$H"; then
  ok "/health = alive"
else
  bad "/health did not return alive: ${H:-<no response>}"
fi

R=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 10 "$BASE/readyz" 2>/dev/null || echo 000)
# readyz requires each backend's /health AND a non-empty /v1/models. On a customer fleet a
# non-200 here usually means one endpoint went away between preflight and now.
[[ "$R" == "200" ]] && ok "/readyz = 200" \
                    || inf "/readyz = $R (a backend may have become unreachable)"

echo
echo "${BOLD}2. the gateway is serving YOUR fleet, not a mock${RST}"
# The single most important check in 0.3. A topology that fails to load does not stop the
# gateway: main.py falls back to MockBackend, /health stays alive, and completions come
# back looking plausible and entirely fabricated. The log line is the only signal.
# Read the log ONCE into a variable rather than piping `docker logs` into `grep -q` four
# times. That is not a tidiness preference — under `pipefail` the pipe form is a race that
# fails toward "no problem found". `grep -q` exits at the first match; if `docker logs` is
# still writing, it takes SIGPIPE and the pipeline reports 141, so the `if` sees FALSE even
# though the pattern WAS present. The backend-selection lines are emitted during startup,
# i.e. near the top of the log, which is exactly when grep exits earliest and the race is
# most likely to be lost. Silently, and on the one check that exists to catch fabricated
# completions. A here-string cannot lose that race.
LOGS="$(docker logs "$CTR" 2>&1 || true)"
if grep -q "gateway_backend_mock" <<<"$LOGS"; then
  bad "the gateway is using its MOCK backend — your topology did not load."
  bad "    completions below are FABRICATED. docker logs $CTR | grep backends_config"
elif grep -q "gateway_backend_topology" <<<"$LOGS"; then
  N=$(grep -o "backend_count=[0-9]*" <<<"$LOGS" | tail -1 | cut -d= -f2)
  ok "topology loaded: ${N:-?} backend(s) wired from your .env"
else
  inf "no backend-selection log line found; cannot confirm which backend is in use"
fi
# Any endpoint the gateway skipped is a silent capability loss (a non-vllm `type:`), so
# surface it rather than leaving it in the logs.
if grep -q "gateway_backend_type_unsupported" <<<"$LOGS"; then
  bad "the gateway SKIPPED at least one endpoint as an unsupported backend type"
fi

echo
echo "${BOLD}3. model catalogue${RST}"
M=$(curl -fsS --max-time 10 "${AUTH[@]}" "$BASE/v1/models" 2>/dev/null || echo "")
if grep -q '"object"[[:space:]]*:[[:space:]]*"list"' <<<"$M"; then
  ok "/v1/models returns a list"
  if [[ -n "$MODEL" ]] && grep -q "$MODEL" <<<"$M"; then
    ok "served model advertised: $MODEL"
  elif [[ -n "$MODEL" ]]; then
    bad "served model '$MODEL' not advertised — CW_FLEET_MODEL may not match your fleet"
  fi
else
  bad "/v1/models unexpected: $(head -c 160 <<<"$M")"
fi

echo
echo "${BOLD}4. fleet visibility, through the gateway's own view${RST}"
F=$(curl -fsS --max-time 10 "${AUTH[@]}" "$BASE/v1/fleet" 2>/dev/null \
    || curl -fsS --max-time 10 "${AUTH[@]}" "$BASE/fleet" 2>/dev/null || echo "")
if [[ -n "$F" ]]; then
  SEEN=$(pyj "
import json,sys
try: d = json.loads(sys.stdin.read())
except Exception: print(0); raise SystemExit
def count(o):
    if isinstance(o, list): return len(o)
    if isinstance(o, dict):
        for k in ('backends','replicas','instances','items'):
            if k in o: return count(o[k])
    return 0
print(count(d))" <<<"$F" 2>/dev/null || echo 0)
  [[ "${SEEN:-0}" -gt 0 ]] && ok "gateway reports $SEEN backend(s)" \
                           || inf "fleet endpoint returned no countable backends"
else
  inf "no fleet endpoint exposed on this build; §2 already confirmed the wiring"
fi

echo
echo "${BOLD}5. a real completion, through the compiled routing path to your fleet${RST}"
if [[ -z "$MODEL" ]]; then
  bad "no served model name was passed to this script"
else
  BODY=$(printf '{"model":"%s","messages":[{"role":"user","content":"Reply with exactly: OK"}],"max_tokens":16,"temperature":0}' "$MODEL")
  T0=$(date +%s%N)
  C=$(curl -sS --max-time 180 -X POST "$BASE/v1/chat/completions" "${AUTH[@]}" \
        -H 'Content-Type: application/json' -d "$BODY" 2>/dev/null || echo "")
  T1=$(date +%s%N)
  MS=$(( (T1 - T0) / 1000000 ))
  if grep -q '"choices"' <<<"$C"; then
    TXT=$(pyj "
import json,sys
d = json.loads(sys.stdin.read())
print((d['choices'][0]['message']['content'] or '').strip()[:60])" <<<"$C" 2>/dev/null || echo "?")
    ok "chat completion returned in ${MS}ms: \"$TXT\""
    UP=$(pyj "
import json,sys
d = json.loads(sys.stdin.read())
u = d.get('usage') or {}
print(f\"prompt={u.get('prompt_tokens','?')} completion={u.get('completion_tokens','?')}\")" <<<"$C" 2>/dev/null || echo "")
    [[ -n "$UP" ]] && inf "token usage: $UP  ${DIM}(billed to your fleet, not to us)${RST}"
  else
    bad "chat completion failed: $(head -c 220 <<<"$C")"
  fi

  echo
  echo "${BOLD}6. streaming${RST}"
  S=$(curl -sS --max-time 180 -N -X POST "$BASE/v1/chat/completions" "${AUTH[@]}" \
        -H 'Content-Type: application/json' \
        -d "${BODY%\}}, \"stream\": true}" 2>/dev/null | head -c 2000 || echo "")
  if grep -q 'data:' <<<"$S"; then
    ok "streaming returned $(grep -c '^data:' <<<"$S" || true) SSE chunks"
  else
    bad "streaming produced no SSE data frames"
  fi
fi

echo
echo "${BOLD}==> $pass passed, $fail failed${RST}"
[[ "$fail" -eq 0 ]] || { echo "  ${RED}smoke test FAILED${RST}"; exit 1; }
echo "  ${GRN}the gateway is serving traffic to your fleet${RST}"
