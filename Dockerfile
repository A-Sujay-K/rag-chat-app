FROM python:3.11-slim

ARG INSTALL_LOCAL_EMBEDDINGS=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ANONYMIZED_TELEMETRY=False \
    PORT=8080

WORKDIR /app

# Install minimal build dependencies for native Python wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install lightweight cloud deps by default (fits Render's 512 MB free tier).
# Set --build-arg INSTALL_LOCAL_EMBEDDINGS=true for local HuggingFace embeddings.
COPY requirements.txt requirements-local.txt ./
RUN if [ "$INSTALL_LOCAL_EMBEDDINGS" = "true" ]; then \
        pip install --no-cache-dir -r requirements-local.txt; \
    else \
        pip install --no-cache-dir -r requirements.txt; \
    fi

# Create a non-root user for runtime security
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser

# Copy application source with non-root ownership
COPY --chown=appuser:appgroup . .

# Ensure writable runtime directories exist and grant non-root ownership of /app
RUN mkdir -p /app/data /app/chroma_db /app/.files \
    && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8080'); urllib.request.urlopen(f'http://127.0.0.1:{port}/', timeout=4)" || exit 1

# Run Chainlit in headless mode listening on platform-injected $PORT
CMD ["sh", "-c", "exec chainlit run app.py --host 0.0.0.0 --port ${PORT:-8080} --headless"]
