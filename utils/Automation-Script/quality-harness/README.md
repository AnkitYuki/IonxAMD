# Cogniware GenAI EvalQ: self-contained quality harness

Everything needed to run the LLM quality evaluation, owned by Cogniware. No
dependency on any upstream private repo. The harness code lives in `app/` and the
bootstrap uses it in place.

The harness serves two models behind OpenAI-compatible endpoints (a model under
test and a judge), runs a set of prompts through the model under test, scores
each answer with classic metrics and an LLM judge, and writes CSVs, a PDF report,
and a hallucination heatmap.

## Layout
- `quality_bootstrap.sh`  Orchestrator (check / prep / run / all / serve / full)
- `evalq-config.yaml`     Our config, stamped over `app/config.yaml` on every run
- `requirements.txt`      Harness client deps
- `app/`                  Harness code, metadata, and dataset
  - `cw-qualitymain.py`   Entrypoint
  - `inference.py`, `llm_judge.py`, `quality_metrics.py`, `reporter.py`, `heatmap.py`
  - `uploadS3.py`         Optional S3 publish
  - `__METADATA__.json`, `config.yaml`, `datasets/alpaca_squad_format.json`

## Models
- Inference (model under test): Llama-3-8B, port 6080
- Judge: Mistral-7B-Instruct, port 5080

GPU placement is automatic (see below). Both can share one GPU or take a card
each.

## Quick start (on the GPU box)
```
chmod +x quality_bootstrap.sh
./quality_bootstrap.sh --stage full --yes --auto --publish s3
```
`full` serves both models, preps the harness, runs the eval, and publishes.
Drop `--publish s3` to just produce the local artifacts.

If the servers are already up, skip serving:
```
./quality_bootstrap.sh --stage run --yes --auto
```

## Stages
- `check`  Probe the endpoints, report what is serving.
- `serve`  Launch both vLLM servers and auto-configure.
- `prep`   Resolve endpoints, ensure harness libraries, warm caches, health gate.
- `run`    Stamp metadata, run the eval, list artifacts.
- `all`    prep + run (servers already up).
- `full`   serve + prep + run + publish.

## What it handles for you
- GPU layout is detected. One GPU means both models share it; two or more means a
  card each. Memory per model is sized from free GPU memory, and each model's
  context is capped (default 8192) so two models co-reside safely.
- The Hugging Face token is read from the environment, then from
  `~/.cache/huggingface/token`. If neither exists it prompts once and saves it,
  so later runs do not ask again.
- The harness reuses an existing environment that already has torch (the vLLM
  venv) and installs only the missing scoring libraries, instead of reinstalling
  torch. This avoids multi-GB downloads and out-of-disk failures.
- `__METADATA__.json` is stamped at run time from the detected model, judge,
  GPU hardware, vLLM version, CUDA version, and dataset, so results are labeled
  correctly.

## vLLM version
By default, on a bare box the script installs the current vLLM release and lets
it pull a matching torch. On most boxes it never installs anything, because it
reuses a vLLM that is already present. Pin a specific version only on a box whose
GPU driver is too old for the latest wheel:
```
EVALQ_VLLM_VERSION=0.10.1.1 ./quality_bootstrap.sh --stage full --yes --auto
```
If serving fails to become healthy on a bare-box install, an old driver is the
usual cause; set the pin above and re-run.

## Publishing to S3
`--publish s3` uploads results if `boto3` and AWS credentials are present. Without
them the run still completes and writes everything locally, then skips the upload
with a warning.

## Useful env overrides
```
EVALQ_HOST, EVALQ_INFER_PORT, EVALQ_JUDGE_PORT      endpoints
EVALQ_INFER_MODEL, EVALQ_JUDGE_MODEL                models
EVALQ_INFER_GPU, EVALQ_JUDGE_GPU, EVALQ_GPU_MEM     GPU placement / memory
EVALQ_MAX_MODEL_LEN                                 context cap (default 8192)
EVALQ_VLLM_VERSION                                  pin vLLM (old-driver boxes)
EVALQ_DATASET, EVALQ_NPROMPTS                       what to evaluate
EVALQ_HW, EVALQ_USECASE, EVALQ_NOTES,               metadata label overrides
  EVALQ_PRODUCT_NAME, EVALQ_TEST_LABEL
HF_TOKEN                                            skip the token prompt
```

## Notes
- Judge scores run 1.0 (low) to 5.0 (high). Hallucination is inverted: 1.0 means
  no hallucination. Do not read it like the other judge scores.
- Low BLEU / ROUGE is normal for open-ended generation. Read correctness from the
  judge and the semantic metrics (BERTScore, semantic similarity).
