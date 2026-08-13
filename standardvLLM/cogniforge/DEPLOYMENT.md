# CogniForge 0.7 — Deployment Guide

Run the Cogniware Inference Platform in front of **inference servers you already run**.
Four commands to install; one file to write.

**What you need:** a Linux host with Docker Engine + Compose v2 and `curl`, network
reachability from that host to your fleet, and a GitHub token with `read:packages` for
the image. No GPU, no NVIDIA driver, no Python on the deployment host.

**What your fleet must serve**, on every endpoint: `GET /health`, `GET /v1/models`
(non-empty), `POST /v1/chat/completions`. vLLM (NVIDIA and AMD/ROCm), SGLang and TGI all
qualify. A proxy exposing only `/v1` does not.

---

## 1. Install

```bash
# 1. authenticate — the password is your TOKEN, not your GitHub password
echo "<your-token>" | docker login ghcr.io -u <your-github-user> --password-stdin

# 2. pull the platform image (~380 MB)
docker pull ghcr.io/cogniware-inc/cogniforge-minimal:0.7

# 3. have the image write its launcher onto this host
docker run --rm -v "$PWD:/out" --user "$(id -u):$(id -g)" \
  --entrypoint /opt/cogniforge/bin/python3 \
  ghcr.io/cogniware-inc/cogniforge-minimal:0.7 /app/bootstrap/extract.py /out
```

Step 3 starts nothing and needs no privileges — it copies six files into the directory you
mounted, then discards the container. It runs `python3` rather than `cp` because the image
has no shell: hardening removed it.

You now have `cogniforge/` — that is the whole installation:

```
cogniforge/
├── launch.sh              the only command you run
├── DEPLOYMENT.md          this guide
├── .env.example           the configuration contract, commented per variable
├── image.env              which platform image this deployment uses
├── verify/                posture proof + end-to-end smoke test
└── deploy/generated/      rendered stack (created on first launch)
```

## 2. Configure

```bash
cd cogniforge
cp .env.example .env
chmod 600 .env          # it will hold your fleet key
$EDITOR .env
```

The minimum is one line — `CW_FLEET_URLS=http://10.0.0.11:8000`. A realistic file:

```bash
CW_FLEET_URLS=http://10.0.0.11:8000,http://10.0.0.12:8000
CW_BACKEND_API_KEY=<what you passed to `vllm serve --api-key`>
CW_FLEET_MODEL=llama-3.3-70b-instruct
CW_FLEET_MAX_NUM_SEQS=64                 # your engines' --max-num-seqs — see below
CW_GATEWAY_PORT=8000

CW_API_REQUIRE_AUTH=true
CW_API_AUTH_METHOD=api_key
CW_API_AUTH_KEYS={"a-key-your-clients-present":{"tenant":"default","roles":["viewer"]}}
```

Write plain `KEY=VALUE`, unquoted, one per line, no `export` — this file is read by bash,
docker and compose, which disagree about quoting. `CW_API_AUTH_KEYS` is the one exception:
it is JSON and its keys need double quotes. Use `CW_API_AUTH_KEYS_FILE` to sidestep that.

URLs are **base only**: `http://host:8000`, never `http://host:8000/v1`.

## 3. Launch

```bash
./launch.sh --probe-only     # check the fleet is reachable; start nothing
./launch.sh                  # probe, render, start, verify, smoke-test
```

`launch.sh` reads your `.env`, preflights the host, pulls the image if absent, probes every
endpoint **from inside a container** (which is where the gateway runs), regenerates
`deploy/generated/`, starts the gateway, and refuses to report success if the gateway fell
back to its mock backend. The probe runs before anything starts, so a wrong address or a
rejected key surfaces in seconds.

| flag | effect |
|---|---|
| `--env-file <path>` | use another configuration file (default `./.env`) |
| `--probe-only` | check the fleet; start nothing |
| `--dry-run` | render and print the resolved stack; start nothing. **Prints your fleet key** |
| `--status` / `--down` | what is running / tear it down |
| `--verify-only` | re-run the confidential-posture verification |
| `--env-template` | print the annotated `.env` template from the image |
| `--image <ref>` | override the platform image — use this to pin a digest |
| `--no-pull` | require the image to be local; never pull (air-gap) |
| `--no-smoke` | skip the smoke test — send no completion to your fleet |

## 4. Settings that matter

Everything else has a working default; `.env.example` documents the full set.

| variable | default | purpose |
|---|---|---|
| `CW_FLEET_URLS` | *required* | comma-separated base URLs. The first is the primary backend |
| `CW_BACKEND_API_KEY` | *(empty)* | what CogniForge presents **to your fleet**. One key for the whole fleet |
| `CW_FLEET_MODEL` | *discovered* | served model name; a mismatch warns loudly |
| `CW_FLEET_MAX_NUM_SEQS` | *→ 256 assumed* | your engines' `--max-num-seqs`. **Cannot be discovered — declare it** |
| `CW_FLEET_MAX_NUM_BATCHED_TOKENS` | *derived* | your engines' `--max-num-batched-tokens` |
| `CW_GATEWAY_PORT` | `8000` | host port for the CogniForge API |
| `CW_FLEET_NETWORK` | *(empty)* | existing docker network to join so your fleet's service names resolve |
| `CW_API_REQUIRE_AUTH` | `true` | **on by default** — an empty `.env` yields a gateway that rejects unauthenticated calls |
| `CW_API_AUTH_METHOD` | `stub` | `api_key` for real SHA-256 verification; `stub` is header-presence only |
| `CW_API_AUTH_KEYS` / `_FILE` | *(empty)* | the keys **your clients present to CogniForge**. The file wins if both are set |
| `CW_API_WARMUP_ENABLED` | `true` | 2 real completions per endpoint at startup — a real cost on a metered fleet |
| `CW_WITH_REDIS` | `0` | add redis as the CogniKV registry (optional, off) |

**Declare `CW_FLEET_MAX_NUM_SEQS`.** It is not reported on `/v1/models` or `/metrics`, so
a blank value makes the gateway assume 256 sequences per endpoint. If your engines run 64,
each is credited four times its real concurrency, over-admitted, and ranked as having spare
capacity while saturated. Nothing errors — it just routes badly under load.

**Networking.** Your fleet lives outside this compose project, so inside the container
`localhost` is the *gateway*. Three supported shapes:

| your fleet is… | `.env` |
|---|---|
| on other hosts (normal) | `CW_FLEET_URLS=http://10.0.0.11:8000` — routable as written |
| on this host, ports published | `CW_FLEET_URLS=http://localhost:8001` — rewritten to `host.docker.internal` |
| on this host, own compose project | add `CW_FLEET_NETWORK=theirproject_default` |

## 5. Verify

Both scripts run at the end of every launch; run them any time:

```bash
./launch.sh --verify-only
./verify/verify_confidential.sh ghcr.io/cogniware-inc/cogniforge-minimal:0.7 8000
```

Expect `20 passed, 0 failed` against a running deployment, `16 passed, 0 failed`
standalone — four checks (read-only rootfs, dropped capabilities, no-new-privileges,
`/app` not writable) are properties of how the container is *run*, so a standalone run
reports on what it can see rather than passing checks it did not perform.

What it does not protect against, stated plainly: `python3` remains and is a code-execution
path; compilation hides the mechanism but pydantic still yields config field names; a root
user on the host can dump process memory; and your fleet's posture is yours, not ours.

## 6. Air-gapped

Cogniware supplies `cogniforge-minimal-0.7.tar.zst`. There is no engine image and no
weights to move.

```bash
zstd -d < cogniforge-minimal-0.7.tar.zst | docker load
docker load < redis.tar          # only if CW_WITH_REDIS=1

docker run --rm -v "$PWD:/out" --user "$(id -u):$(id -g)" \
  --entrypoint /opt/cogniforge/bin/python3 \
  ghcr.io/cogniware-inc/cogniforge-minimal:0.7 /app/bootstrap/extract.py /out

cd cogniforge && cp .env.example .env && $EDITOR .env
./launch.sh --no-pull
```

## 7. When it does not come up

| symptom | cause |
|---|---|
| "the gateway fell back to its MOCK backend" | the topology failed to load. `docker logs cogniforge \| grep gateway_backend_topology` — a healthy wiring logs `backend_count=N` |
| every request 401 | auth is on by default. Set `CW_API_AUTH_METHOD=api_key` with keys, or `CW_API_REQUIRE_AUTH=false` on a private bench |
| probe fails but `curl` from the host works | the probe runs inside a container, where `localhost` is not the host's. See the networking table |
| `/health` ok, `/v1/models` 404 | the OpenAI API is not served there. vLLM must run as `vllm serve`, not the legacy `api_server` |
| "credential rejected (HTTP 401)" in preflight | `CW_BACKEND_API_KEY` ≠ your endpoint's `--api-key`. This is the fleet key, not the client key |
| "container 'cogniforge' already belongs to…" | another deployment on this host. Set `CW_CONTAINER_NAME` and `CW_GATEWAY_PORT` |
| healthy but unreachable | empty PORTS in `docker ps` — a container left by a failed launch. `docker rm -f cogniforge && ./launch.sh` |
| crash-loop | fails fast after 3 restarts with the last 25 log lines. Your fleet is untouched, so retrying costs nothing |
| `docker pull` denied | the package is private; authenticate with a `read:packages` token |

## 8. Known limits

1. **One key and one model for the whole fleet.** All endpoints are pooled behind a single
   model entry with a single backend key. Run one deployment per model or per key
   (distinct `CW_CONTAINER_NAME` and `CW_GATEWAY_PORT`).
2. **Capacity is fleet-wide too.** `CW_FLEET_MAX_NUM_SEQS` and
   `CW_FLEET_MAX_NUM_BATCHED_TOKENS` are emitted as engine-level defaults for every
   endpoint. Mixed concurrency limits cannot be described exactly — declare the smallest.
3. **Every backend is declared `type: vllm`.** ROCm vLLM, SGLang and TGI all speak the same
   OpenAI HTTP and are declared as `vllm` regardless. That is deliberate.
4. **Your fleet must serve `GET /health`.** A bare `/v1`-only proxy fails preflight.
5. **Startup warmup spends your tokens** — 2 completions per endpoint per restart, on by
   default.
6. **`--dry-run` prints your fleet key.** Treat its output as a secret.

---

`CW_IMAGE` in `image.env` is a tag, not a digest — the launcher ships inside the image, so
the image cannot know its own digest at packaging time. The digest is published with the
release; pin it with `./launch.sh --image ghcr.io/cogniware-inc/cogniforge-minimal@sha256:…`
for a deployment that cannot drift.

*Copyright (c) 2026 CogniwareAI. All rights reserved.*
