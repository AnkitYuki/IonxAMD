#!/bin/bash

KEY="${KEY:-EMPTY}"
curl -s http://10.0.0.63:8000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"llama-3.1-70b-instruct","messages":[{"role":"user","content":"Hello, how are you?"}],"max_tokens":16}'
# → 200; the request runs as tenant "acme" (derived from the key, no X-Tenant-ID needed)

