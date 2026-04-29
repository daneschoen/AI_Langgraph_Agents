# ---------------------------------------------------------------------------
# Stage 1: builder — install dependencies
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency manifests first (better layer caching)
COPY pyproject.toml ./

# Install all runtime dependencies into a dedicated prefix
RUN pip install --upgrade pip \
    && pip install --prefix=/install \
       fastapi \
       "uvicorn[standard]" \
       pydantic \
       pydantic-settings \
       langchain-anthropic \
       langchain-community \
       langchain-experimental \
       langgraph \
       tavily-python \
       httpx \
       beautifulsoup4 \
       pandas \
       scipy \
       structlog \
       python-dotenv

# ---------------------------------------------------------------------------
# Stage 2: runtime — slim image
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY app/ ./app/

# Non-root user for security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Port the application listens on
EXPOSE 8000

# Health check (uses the liveness endpoint)
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
