# MimicXR runtime image.
# Core image runs the sim path and the benchmark out of the box. Hardware extras
# (Unitree SDK, Pinocchio, onnxruntime) are layered in for deployment images.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# System deps kept minimal; add libgl/libglib only if you enable opencv (xr extra).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs

# Install the package (core only). Add extras with, e.g.:
#   pip install .[ik,policy,comms]
RUN pip install --upgrade pip && pip install .

COPY tests ./tests

# Default to the latency benchmark so `docker run <img>` does something useful.
ENTRYPOINT ["mimicxr-bench"]
CMD ["--ticks", "1000", "--hz", "120"]
