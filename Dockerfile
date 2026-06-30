FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /workspace

# Install minimal OS utilities required for dependency compiles
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Optimize layer caching structures by copying requirements separately
COPY requirements.txt /workspace/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code into place
COPY ./app /workspace/app

# main.py loads the "champion" model from the MLflow registry at startup,
# not from a models/ folder, so the registry's local store (mlruns/) has
# to ship inside the image instead. This requires running
# train_pipeline.py locally at least once before building the image, so
# mlruns/ actually exists to copy. There is no models/ COPY here anymore:
# it isn't read by the app, and COPY fails the build entirely if that
# folder doesn't happen to exist locally.
COPY ./mlruns /workspace/mlruns

# Run as a non-root user rather than the container default root.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# Reflects real model readiness, not just process liveness, since
# /health itself distinguishes "server is up" from "server is up but
# the champion model failed to load."
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health').read()" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]