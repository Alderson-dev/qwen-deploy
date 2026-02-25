# Qwen3-Coder-Next-FP8 on RunPod Serverless (Load Balancer Mode)
#
# Base image: official vLLM OpenAI-compatible server
# This pins to a version that includes Qwen3-Coder-Next and FP8 support.
# To pin to a specific vLLM release, replace `latest` with e.g. `v0.9.1`.
FROM vllm/vllm-openai:latest

WORKDIR /app

# Install proxy dependencies only (vLLM already in base image)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
RUN chmod +x ./src/start.sh

# ── Default environment variables ─────────────────────────────────────────────
# Override any of these at deploy time via RunPod endpoint environment settings.

# Model
ENV MODEL_NAME="Qwen/Qwen3-Coder-Next-FP8"

# Parallelism — 4 GPUs (H100 80 GB each) is the recommended minimum for this model.
# Adjust to match the GPU count you configure on the RunPod endpoint.
ENV TENSOR_PARALLEL_SIZE="4"

# Context length. The model supports up to 262 144 tokens but KV-cache is
# proportional; 32 768 is a safe starting point. Increase if you have spare VRAM.
ENV MAX_MODEL_LEN="32768"

ENV GPU_MEMORY_UTILIZATION="0.95"

# Internal vLLM HTTP port (not exposed externally)
ENV VLLM_PORT="8000"

# RunPod routes traffic to this port
ENV PORT="80"

# Set to "true" to disable CUDA graphs (slower but lower memory overhead)
ENV ENFORCE_EAGER="false"

# Seconds between vLLM health polls during startup
ENV HEALTH_CHECK_INTERVAL="5"

# Accelerate HuggingFace Hub downloads
ENV HF_HUB_ENABLE_HF_TRANSFER="1"

# Required for multi-GPU Ray workers inside the container
ENV VLLM_WORKER_MULTIPROC_METHOD="spawn"

# ── Entrypoint ────────────────────────────────────────────────────────────────
# Override the base image ENTRYPOINT ("vllm serve") with our own startup script.
# Without this, CMD ["/app/src/start.sh"] would be passed as the MODEL argument
# to vllm serve, causing vLLM to try loading start.sh as a model config JSON.
ENTRYPOINT ["/app/src/start.sh"]
