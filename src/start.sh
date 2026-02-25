#!/bin/bash
# Startup script for Qwen3-Coder-Next-FP8 on RunPod serverless (load balancer mode).
#
# 1. Launches the vLLM OpenAI-compatible server in the background.
# 2. Launches the FastAPI proxy (main.py) in the foreground.
#    The proxy exposes /ping for RunPod health checks and forwards all
#    other requests to the vLLM server.

set -euo pipefail

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-Coder-Next-FP8}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-coder}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"
VLLM_PORT="${VLLM_PORT:-8000}"
PORT="${PORT:-80}"
ENFORCE_EAGER="${ENFORCE_EAGER:-false}"

echo "============================================================"
echo " Qwen3-Coder-Next-FP8 — RunPod Load Balancer Worker"
echo "============================================================"
echo " Model              : ${MODEL_NAME}"
echo " Tensor parallel    : ${TENSOR_PARALLEL_SIZE}"
echo " Max model length   : ${MAX_MODEL_LEN}"
echo " GPU mem utilization: ${GPU_MEMORY_UTILIZATION}"
echo " vLLM internal port : ${VLLM_PORT}"
echo " Proxy port         : ${PORT}"
echo "============================================================"

# ── Build vLLM argument array ──────────────────────────────────────────────────
VLLM_ARGS=(
    "--model"                   "${MODEL_NAME}"
    "--port"                    "${VLLM_PORT}"
    "--host"                    "127.0.0.1"
    "--tensor-parallel-size"    "${TENSOR_PARALLEL_SIZE}"
    "--max-model-len"           "${MAX_MODEL_LEN}"
    "--gpu-memory-utilization"  "${GPU_MEMORY_UTILIZATION}"
    "--trust-remote-code"
    "--enable-auto-tool-choice"
    "--tool-call-parser"        "qwen3_coder"
    "--served-model-name"       "${SERVED_MODEL_NAME}"
)

# Sampling defaults recommended by Qwen team
VLLM_ARGS+=(
    "--temperature"             "1.0"
)

# FP8 KV cache (only supported on Hopper+ GPUs; safe to leave on for H100)
if [ "${ENABLE_FP8_KV_CACHE:-true}" = "true" ]; then
    VLLM_ARGS+=("--kv-cache-dtype" "fp8")
fi

# CUDA graphs can be disabled to reduce peak memory during warm-up
if [ "${ENFORCE_EAGER}" = "true" ]; then
    VLLM_ARGS+=("--enforce-eager")
fi

# Optional: chunked prefill — disable if you see latency spikes
if [ "${DISABLE_CHUNKED_PREFILL:-false}" = "true" ]; then
    VLLM_ARGS+=("--no-enable-chunked-prefill")
fi

# ── Launch vLLM ───────────────────────────────────────────────────────────────
echo "[start.sh] Launching vLLM server..."
vllm serve "${VLLM_ARGS[@]}" &
VLLM_PID=$!
echo "[start.sh] vLLM PID: ${VLLM_PID}"

# ── Launch proxy ──────────────────────────────────────────────────────────────
echo "[start.sh] Launching proxy on port ${PORT}..."
python3 /app/src/main.py

# If proxy exits (shouldn't happen normally), tear down vLLM too
echo "[start.sh] Proxy exited — shutting down vLLM (PID ${VLLM_PID})"
kill "${VLLM_PID}" 2>/dev/null || true
