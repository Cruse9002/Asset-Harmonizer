FROM python:3.12-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    imagemagick \
    ffmpeg \
    libsndfile1 \
    sox \
    libsox-fmt-all \
    libcairo2 \
    libgdk-pixbuf-2.0-0 \
    libpango-1.0-0 \
    libpangocairo-1.0-0 \
    shared-mime-info \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.14@sha256:c27ad011934a5ce853963fef628d402706dac38f6621bf9ccdae416e8fb225e8 /uv /usr/local/bin/uv

WORKDIR /app

RUN uv venv /app/.venv && \
    uv pip install --python /app/.venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    uv pip install --python /app/.venv/bin/python \
      fastmcp \
      rembg \
      onnxruntime \
      pixeloe \
      pillow \
      pedalboard \
      numpy \
      soundfile \
      ffmpeg-normalize \
      cairosvg \
      pyfxr

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /app/.venv/bin/python \
      "resvg-py>=0.2.0" \
      "pyloudnorm>=0.1.1"

COPY pyproject.toml ./
COPY src/ /app/src/
COPY harmonizer_mcp.py harmonizer_core.py harmonizer_generators.py ./

RUN uv pip install --python /app/.venv/bin/python --no-deps --no-build-isolation -e /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    U2NET_HOME=/root/.u2net \
    REMBG_HOME=/root/.rembg \
    MCP_TRANSPORT=http \
    MCP_HOST=0.0.0.0 \
    MCP_PORT=8788 \
    MCP_PATH=/mcp \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    NUMEXPR_NUM_THREADS=2 \
    TORCH_NUM_THREADS=2 \
    ORT_INTRA_OP_THREADS=2 \
    REMBG_CACHE_SIZE=2 \
    PYTHONUNBUFFERED=1

EXPOSE 8788

CMD ["python", "/app/harmonizer_mcp.py"]

FROM runtime AS dev

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /app/.venv/bin/python \
      "pytest>=8.0" \
      "pytest-asyncio>=0.24"

COPY tests/ /app/tests/
COPY smoke_test.py /app/smoke_test.py
