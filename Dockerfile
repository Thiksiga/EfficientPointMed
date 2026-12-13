FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1

# Runtime libs needed by open3d / opencv
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 libx11-6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY efficientpointmed ./efficientpointmed
COPY scripts ./scripts
COPY rendering ./rendering

# dataset/ and output/ are mounted as volumes, not baked into the image
VOLUME ["/app/dataset", "/app/output"]

# Default: main pipeline. Override with e.g.: docker compose run app python scripts/analysis/npy_print.py
CMD ["python", "-m", "efficientpointmed.preprocessing.pointcloud_pipeline"]
