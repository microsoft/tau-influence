#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# Start one Ollama server per GPU for a study run. GPU0 serves the fixed roles (customer
# simulator and NL-assertion judge, gemma3:27b); GPU1-3 serve the agents under test. Every
# server uses OLLAMA_CONTEXT_LENGTH=32768 (docs/preregistration.md, serving amendment).
#
# Usage: scripts/start_ollama_pool.sh [--stop]
# Ports: GPU0 11450, GPU1 11441, GPU2 11442, GPU3 11443 (override with POOL_PORTS="a b c d").
set -euo pipefail

read -r -a PORTS <<< "${POOL_PORTS:-11450 11441 11442 11443}"   # index == GPU id
LOG_DIR="${POOL_LOG_DIR:-${TMPDIR:-/tmp}/tau-influence-ollama}"
CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-32768}"
mkdir -p "$LOG_DIR"

if [ "${1:-}" = "--stop" ]; then
  for port in "${PORTS[@]}"; do
    pid_file="$LOG_DIR/$port.pid"
    [ -f "$pid_file" ] || continue
    kill "$(cat "$pid_file")" 2>/dev/null && echo "stopped :$port" || echo ":$port not running"
    rm -f "$pid_file"
  done
  exit 0
fi

for gpu in "${!PORTS[@]}"; do
  port="${PORTS[$gpu]}"
  if curl -sf -m 2 "http://127.0.0.1:$port/api/version" >/dev/null; then
    echo "already up :$port (GPU$gpu)"; continue
  fi
  CUDA_VISIBLE_DEVICES="$gpu" OLLAMA_HOST="127.0.0.1:$port" OLLAMA_MAX_LOADED_MODELS=1 \
    OLLAMA_CONTEXT_LENGTH="$CONTEXT_LENGTH" setsid ollama serve >"$LOG_DIR/$port.log" 2>&1 &
  echo $! >"$LOG_DIR/$port.pid"
  echo "starting :$port (GPU$gpu)"
done
for port in "${PORTS[@]}"; do
  for _ in $(seq 1 30); do
    curl -sf -m 2 "http://127.0.0.1:$port/api/version" >/dev/null && break
    sleep 1
  done
  curl -sf -m 2 "http://127.0.0.1:$port/api/version" >/dev/null || { echo "error: :$port did not start" >&2; exit 1; }
done
echo "pool up: ${PORTS[*]} (logs in $LOG_DIR); check with scripts/preflight_pool.py"
