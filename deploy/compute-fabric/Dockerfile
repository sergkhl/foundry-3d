# syntax=docker/dockerfile:1.7
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    COMPUTE_FABRIC_CONTRACTS_DIR=/app/contracts \
    COMPUTE_FABRIC_CACHE_DIR=/var/cache/compute-fabric \
    COMPUTE_ONNX_PROVIDERS=CPUExecutionProvider

WORKDIR /app

# Install uv for fast, reproducible wheel installation.
RUN pip install --no-cache-dir uv

# Copy shared contracts and compute_fabric package from foundry-3d build context (context: ../..).
COPY contracts /app/contracts
COPY python/compute_fabric /app/python/compute_fabric

# Install compute_fabric with onnxruntime CPU EP into an isolated venv and verify CPUExecutionProvider.
RUN uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python --no-cache /app/python/compute_fabric \
    && python -c "import onnxruntime as ort; assert 'CPUExecutionProvider' in ort.get_available_providers()"

# Run strictly as a non-root user with a writable cache directory for CPU avatar finalize bakes.
RUN mkdir -p /var/cache/compute-fabric /models \
    && chown -R 10001:10001 /var/cache/compute-fabric /app

USER 10001:10001

EXPOSE 8790

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; resp = urllib.request.urlopen('http://127.0.0.1:8790/v1/health', timeout=3); sys.exit(0 if resp.status == 200 else 1)"]

CMD ["uvicorn", "compute_fabric.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8790"]
