# Cogniware AIPerf: self-contained performance harness

The **performance twin of `quality-harness/`**. Everything needed to run an
[AIPerf](https://github.com/ai-dynamo/aiperf) throughput/latency benchmark against a
served vLLM model, owned by Cogniware and driven by one orchestrator. No dependency
on anything outside this folder.

The harness runs an optional **warmup**, then a **concurrency sweep** against an
OpenAI-compatible `/v1/chat/completions` endpoint, consolidates the per-concurrency
AIPerf CSVs into a single averaged report, stamps run metadata, and optionally
publishes to S3.

## Layout
- `perf_bootstrap.sh`  Orchestrator (check / setup / run / all / full)
- `aiperf-sweep.sh`    The warmup + sweep + report (env-parametrized)
- `requirements.txt`   Client deps (aiperf, pandas; boto3 for `--publish s3`)
- `uploads3.py`        Optional S3 publish
- `__METADATA__.json`  Run label stamped into each report

## Quick start (on the GPU box)
```
chmod +x perf_bootstrap.sh aiperf-sweep.sh
export PERF_API_KEY="<gateway key>"   # or pass --api-key on each call

# Prove the whole pipeline end-to-end in ~1 min:
./perf_bootstrap.sh --stage all --smoke

# Full sweep:
./perf_bootstrap.sh --stage all

# Full sweep + publish to S3:
./perf_bootstrap.sh --stage full --publish s3
```

## Endpoint
The harness targets the **Cogniware gateway on `:8000`** (the default). It is
auth-gated, so a bearer key is required — pass `--api-key` or set `PERF_API_KEY`.
Do **not** point the harness at the raw vLLM server on `:8001`; all load goes
through the gateway.

## Stages
- `check`  Probe aiperf + the endpoint; report readiness. No changes.
- `setup`  Create the venv and install client deps. Skipped automatically if aiperf
           and pandas are already available (force with `--force-venv`).
- `run`    Warmup + concurrency sweep, then build the report.
- `all`    setup + run.
- `full`   setup + run + publish to S3.

## What it handles for you
- **Warmup is separate and excluded from the report** — it primes the KV cache / prefix
  and its numbers never pollute the measured points.
- **Success rate is derived** — AIPerf emits no success-rate metric, so it is computed
  from valid vs. error request counts. A clean run omits the error row entirely, which
  is read as zero errors (not unknown).
- **Auth is handled** — the gateway bearer key comes from `--api-key` or `PERF_API_KEY`,
  and the `Authorization` header is only attached when a key is actually set.
- **Publishing is opt-in** — a plain run writes everything under `results/` and never
  needs AWS credentials.

## Reports (written to `results/`)
- `results/<run_id>_averaged.csv`          Full per-concurrency metrics (all columns)
- `results/<run_id>_averaged_console.csv`  Slim console view
- `results/<run_id>_metadata.json`         Run metadata (from `__METADATA__.json`)
- `results/benchmarks_current_run/`        Raw AIPerf artifacts per concurrency

## Useful env / flag overrides
```
--host / --port / --url        endpoint (default localhost:8000)
--api-key                      bearer key for the gateway (or set PERF_API_KEY)
--served-name / --model        served name + HF tokenizer id
--concurrencies "32 64 128"    the sweep
--duration / --warmup-duration per-phase seconds
--no-warmup                    skip the warmup leg
--smoke                        fast preset: "1 2" @ 20s, short warmup
--publish s3                   upload metadata + averaged CSV
--force-venv                   build/use the venv even if aiperf is on PATH
```

### Custom dataset (optional)
Synthetic ISL/OSL is the default and keeps the harness self-contained. To replay a
pre-generated config-aware KV/prefix dataset instead:
```
USE_CUSTOM_DATASET=1 CUSTOM_DATASET=/path/to/dataset.jsonl ./perf_bootstrap.sh --stage run
```
A matching `<dataset>.warmup.jsonl` must sit next to it.

## Notes
- Judge/quality metrics live in the sibling `quality-harness/`. This harness is purely
  about serving performance (throughput, TTFT, TPOT, latency percentiles).
- Low per-request numbers at high concurrency are expected — read throughput
  (`out_tps`) alongside the latency percentiles, not in isolation.
