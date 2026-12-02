# d2d (DNA to Display) in one container: the dashboard, every pipeline stage and the
# segmentation zoo, for the desktop app (d2d/desktop) on Windows, Linux and macOS.
#
# Build from the repository root (the .dockerignore there keeps data, results and models out):
#   docker build -f d2d/docker/Dockerfile -t d2d:latest .
# Run (the desktop app does this for you):
#   docker run --rm -p 127.0.0.1:8765:8765 --gpus all \
#     -v <workspace>:/workspace -v <models folder>:/app/models -v <data folder>:/data/0 \
#     -e D2D_PATH_MAP="<data folder>=/data/0" d2d:latest
#
# Model weights are not in the image: /app/models is the user's models folder (the root
# segmenter, and models/segmentation_zoo for the zoo's weights, downloaded there on first use).
# The zoo models that need their own Python environment (micro-SAM, Omnipose, HoVer-Net) are
# built into the image under /opt/zoo-envs, because the user's own environments are for their OS.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_CACHE_DIR=/tmp/uv-cache \
    D2D_WORKSPACE=/workspace \
    D2D_ZOO_ENVS=/opt/zoo-envs \
    D2D_IN_CONTAINER=1

# OpenCV (ultralytics, cellpose) needs these system libraries.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8.4 /uv /uvx /usr/local/bin/

WORKDIR /app
# Dependencies first (a cached layer while the code changes), exactly as locked.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --extra segmentation --no-install-project && rm -rf /tmp/uv-cache

COPY code/ code/
COPY d2d/ d2d/

# The isolated zoo models, each in its own environment (they pin other numpy/tifffile versions).
ARG ZOO_ENVS="micro_sam omnipose hovernet"
RUN for m in $ZOO_ENVS; do /opt/venv/bin/python -m d2d.zoo install "$m" || exit 1; done \
    && rm -rf /tmp/uv-cache /app/.uv-cache /app/models

EXPOSE 8765
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s CMD \
    /opt/venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/settings')" || exit 1
CMD ["/opt/venv/bin/python", "-m", "d2d", "dashboard", "--host", "0.0.0.0", "--port", "8765"]
