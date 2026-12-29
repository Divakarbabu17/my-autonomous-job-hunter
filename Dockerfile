# One image for both the FastAPI API and the Streamlit dashboard; docker-compose.yml
# picks the command. Ollama and model weights are NOT included: the API calls the
# Ollama service running natively on the Windows host.

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DATA_DIR=/app/data \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

WORKDIR /app

# Dependencies first so code edits don't invalidate this layer. Versions are pinned by
# the constraints file, generated from the tested local environment.
COPY requirements.txt docker/constraints.txt ./
RUN pip install -r requirements.txt -c constraints.txt

# Chromium (+ its system libraries) for filling in application forms. libatomic1 is needed
# by Playwright's bundled Node driver on the slim base image. Installed to a shared
# path so the unprivileged runtime user can launch it. Adds roughly 500 MB to the image.
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 \
    && python -m playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/* \
    && chmod -R a+rx /ms-playwright

# Run as an unprivileged user; /app/data is the persistent volume mount point.
RUN groupadd --system app && useradd --system --gid app --home-dir /app app \
    && mkdir -p /app/data && chown app:app /app/data

COPY --chown=app:app app ./app
COPY --chown=app:app run.py ./
COPY --chown=app:app docker/entrypoint.py ./docker/entrypoint.py

USER app

EXPOSE 8000 8501

ENTRYPOINT ["python", "/app/docker/entrypoint.py"]
CMD ["python", "run.py", "api"]
