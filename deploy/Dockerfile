# One image = model server (vLLM) + Forge AI platform.
# Built by GitHub Actions (no PC needed) and run on a rented GPU pod.
#
# The same image runs on any supported GPU: FORGE_PROFILE picks the model when the
# pod starts (default h200-nvl = Qwen3.8-27B on one H200 NVL). See README.md.
#
# To pin a vLLM release instead of the newest one, build with
#   --build-arg VLLM_IMAGE=vllm/vllm-openai:<version>
ARG VLLM_IMAGE=vllm/vllm-openai:latest
FROM ${VLLM_IMAGE}

WORKDIR /app
COPY requirements.txt /app/requirements.txt

# vLLM images install Python packages with uv; fall back to pip on older images.
# Packages vLLM already ships (starlette, uvicorn, pydantic) are left as they are.
RUN if command -v uv >/dev/null 2>&1; then uv pip install --system --no-cache -r /app/requirements.txt; \
    else python3 -m pip install --no-cache-dir -r /app/requirements.txt; fi

# Qwen3.8 needs transformers 5.8+ for its processor classes (vLLM recipe). Newer
# vLLM images already have it; only upgrade when the base image is older.
RUN python3 -c "import sys, transformers as t; sys.exit(0 if tuple(int(x) for x in t.__version__.split('.')[:2]) >= (5, 8) else 1)" \
    || (if command -v uv >/dev/null 2>&1; then uv pip install --system --no-cache -U "transformers>=5.8.0"; \
        else python3 -m pip install --no-cache-dir -U "transformers>=5.8.0"; fi) \
 && python3 -c "import vllm, transformers; print('vLLM', vllm.__version__, '| transformers', transformers.__version__)"

COPY backend /app/backend
COPY frontend /app/frontend
COPY deploy/start.sh /app/start.sh
RUN chmod +x /app/start.sh

# Everything that should survive a pod restart lives on the /workspace volume:
# projects + database, the model download, and compiled GPU kernels.
ENV FORGE_PROFILE=h200-nvl \
    FORGE_DATA_DIR=/workspace/forge-data \
    FORGE_CACHE_DIR=/workspace/cache \
    HF_HOME=/workspace/hf-cache \
    FORGE_PORT=7860 \
    FORGE_MODEL_BASE_URL=http://127.0.0.1:8000/v1 \
    PYTHONUNBUFFERED=1
EXPOSE 7860
ENTRYPOINT ["/app/start.sh"]
