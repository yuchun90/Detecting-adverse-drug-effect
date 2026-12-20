# 1. Base: official slim Python 3.12
FROM python:3.12-slim

# 2. Environment settings
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 3. Create the runtime user first (COPY --chown needs it to exist)
RUN useradd --create-home appuser

# 4. Biggest and least-changing first: CPU-only torch
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"

# 5. The model: hand it to appuser while copying
COPY --chown=appuser:appuser bundles/pubmedbert_v1 /app/bundle

# 6. Most-changing last: the code
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[encoder,serve]"

# 7. Tell the API where the bundle is
ENV ADE_BUNDLE=/app/bundle

# 8. Switch to the normal user and check it can read the bundle (fail the build if not)
USER appuser
RUN test -r /app/bundle/model/model.safetensors \
 && test -r /app/bundle/bundle.json \
 || (echo "bundle is missing or not readable by appuser" && exit 1)

# 9. Port, health check, start command
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "ade.api:app", "--host", "0.0.0.0", "--port", "8000"]