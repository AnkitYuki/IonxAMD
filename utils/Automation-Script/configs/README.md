# vLLM YAML profile configs

This directory contains validated composable vLLM deployment profiles.
Each profile lives under configs/<gpu_type>/<gpu_count>x/ and is named
`tp<tp>_dp<dp>.yaml`.

Only TP and DP values differ between profiles; the rest of the configuration
is shared through a common template in `profile_base.yml`.
