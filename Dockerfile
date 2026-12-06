FROM python:3.11-slim

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy project metadata and source first for layer caching
COPY pyproject.toml .
COPY src/ src/

# Editable install: the package resolves its data directory relative to the
# source tree, so CLI and web UI both use /app/data.
RUN pip install --no-cache-dir -e .

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh

# Optional database snapshot (seed/drafts.db.gz), installed on first start.
COPY seed/ seed/

# Where `ietf data pull` and the first start look for a published seed.
ARG SEED_URL=""
ENV IETF_ANALYZER_SEED_URL=${SEED_URL} \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/data \
    && chown -R app:app /app/data
USER app
VOLUME /app/data

EXPOSE 5000

ENTRYPOINT ["entrypoint.sh"]
# Bind 0.0.0.0 so the container is reachable from the host/reverse proxy.
# No --dev flag => PRODUCTION mode (admin routes return 404).
CMD ["python", "src/webui/app.py", "--host", "0.0.0.0", "--port", "5000"]
