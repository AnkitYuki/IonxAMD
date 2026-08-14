#!/bin/bash

# ==========================================================
# ShockWave Performance Test Launcher
# ==========================================================

# -----------------------------
# Editable Parameters
# -----------------------------

RUNS=1
MAX_CONCURRENCY=2048
TASK_TYPE=LanguageTranslation
#TASK_TYPE=Alpaca
PREFIX=vllm-ngpu-p
MOCK_RUN=yes
CONFIG_FILE=shockWave.conf

# -----------------------------
# Execution
# -----------------------------

python3 shockWavePerf.py \
  --runs=${RUNS} \
  --prefix=${PREFIX} \
  --max_concurrency=${MAX_CONCURRENCY} \
  --taskType=${TASK_TYPE} \
  --mock_run=${MOCK_RUN} \
  --config=${CONFIG_FILE}
