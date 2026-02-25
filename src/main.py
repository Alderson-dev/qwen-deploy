"""
RunPod load-balancer proxy for the Qwen3-Coder-Next-FP8 vLLM worker.

Responsibilities:
  - Expose /ping (required by RunPod load balancer)
      204 → worker is still initialising (RunPod will not send traffic)
      200 → worker is healthy and ready
  - Forward every other request transparently to the vLLM OpenAI server
    running on localhost:VLLM_PORT, including streaming SSE responses.
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

# ── Configuration ─────────────────────────────────────────────────────────────

VLLM_PORT = int(os.getenv("VLLM_PORT", "8000"))
VLLM_BASE_URL = f"http://127.0.0.1:{VLLM_PORT}"
PORT = int(os.getenv("PORT", "80"))
HEALTH_CHECK_INTERVAL = int(os.getenv("HEALTH_CHECK_INTERVAL", "5"))

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("proxy")

# ── State ─────────────────────────────────────────────────────────────────────

engine_ready: bool = False

# ── Health poller ─────────────────────────────────────────────────────────────


async def _poll_vllm_health() -> None:
    """Poll vLLM's /health endpoint until it responds 200, then set engine_ready."""
    global engine_ready
    logger.info("Waiting for vLLM to become healthy at %s/health …", VLLM_BASE_URL)
    async with httpx.AsyncClient() as client:
        while True:
            try:
                resp = await client.get(f"{VLLM_BASE_URL}/health", timeout=5.0)
                if resp.status_code == 200:
                    engine_ready = True
                    logger.info("vLLM engine is healthy — proxy now accepting traffic.")
                    return
            except Exception as exc:
                logger.debug("vLLM not ready yet: %s", exc)
            await asyncio.sleep(HEALTH_CHECK_INTERVAL)


# ── App lifespan ──────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(_poll_vllm_health())
    yield
    task.cancel()


app = FastAPI(title="Qwen3-Coder-Next-FP8 Proxy", lifespan=lifespan)

# ── Hop-by-hop headers that must not be forwarded ─────────────────────────────

_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
    }
)


def _forward_headers(headers) -> dict:
    return {k: v for k, v in headers.items() if k.lower() not in _HOP_BY_HOP}


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.get("/ping")
async def ping() -> Response:
    """
    RunPod load balancer health check.

    Returns:
        200  worker is ready — RunPod will route traffic here.
        204  worker is still initialising — RunPod will not route traffic yet.
    """
    if engine_ready:
        return Response(status_code=200, content="OK")
    return Response(status_code=204)


@app.api_route(
    "/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
)
async def proxy(request: Request, path: str) -> Response:
    """Transparent reverse proxy to the vLLM server."""
    if not engine_ready:
        return JSONResponse(
            content={"error": "Engine is initialising — please retry in a moment."},
            status_code=503,
        )

    target_url = f"{VLLM_BASE_URL}/{path}"
    body = await request.body()
    headers = _forward_headers(request.headers)

    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            upstream_req = client.build_request(
                method=request.method,
                url=target_url,
                headers=headers,
                content=body,
                params=request.query_params,
            )
            upstream_resp = await client.send(upstream_req, stream=True)

            resp_headers = _forward_headers(upstream_resp.headers)
            content_type = upstream_resp.headers.get("content-type", "")

            # Stream SSE (server-sent events) responses without buffering
            if "text/event-stream" in content_type:
                return StreamingResponse(
                    upstream_resp.aiter_bytes(),
                    status_code=upstream_resp.status_code,
                    media_type="text/event-stream",
                    headers=resp_headers,
                )

            # Buffer non-streaming responses
            content = await upstream_resp.aread()
            return Response(
                content=content,
                status_code=upstream_resp.status_code,
                media_type=content_type or "application/json",
                headers=resp_headers,
            )

    except httpx.TimeoutException:
        logger.error("Request to vLLM timed out: %s %s", request.method, path)
        return JSONResponse(
            content={"error": "Upstream request timed out."},
            status_code=504,
        )
    except httpx.RequestError as exc:
        logger.error("Proxy request error: %s", exc)
        return JSONResponse(
            content={"error": f"Upstream request failed: {exc}"},
            status_code=502,
        )


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT,
        log_level="info",
        access_log=True,
    )
